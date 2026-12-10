"""End-to-end indexing and hybrid retrieval pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from core.errors import RetrievalError, ValidationError
from core.state import EvidenceChunk
from rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    SentenceTransformerEmbedder,
)
from rag.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunk,
    chunk_document,
    validate_chunk_params,
)
from rag.ingestion.loaders import (
    LoadedDocument,
    generate_doc_id,
    load_bytes,
    load_document,
)
from rag.retrieval.fusion import fuse_results, validate_retrieval_params
from rag.retrieval.lexical import BM25Retriever, TFIDFRetriever
from rag.retrieval.similarity import semantic_search
from rag.storage import DocumentRecord, LocalVectorStore

RAW_DOCS_DIRNAME = "raw_documents"


class IndexingPipeline:
    """Manages document ingestion, chunking, embedding, local persistence, and search."""

    def __init__(
        self,
        *,
        storage_dir: str | Path | None = None,
        embedder: EmbeddingProvider | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        lexical_backend: str = "bm25",
    ) -> None:
        validate_chunk_params(chunk_size, chunk_overlap)
        if lexical_backend not in {"bm25", "tfidf"}:
            raise ValidationError("lexical_backend must be 'bm25' or 'tfidf'.")

        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.embedder: EmbeddingProvider = embedder or SentenceTransformerEmbedder(
            DEFAULT_EMBEDDING_MODEL
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.lexical_backend = lexical_backend

        self.store = LocalVectorStore(
            storage_dir=self.storage_dir,
            embedding_model=self.embedder.model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._lexical_index: BM25Retriever | TFIDFRetriever | None = None

    def _invalidate_lexical_index(self) -> None:
        self._lexical_index = None

    def _get_lexical_index(self) -> BM25Retriever | TFIDFRetriever:
        if self._lexical_index is None:
            chunks = self.store.chunks
            if self.lexical_backend == "tfidf":
                self._lexical_index = TFIDFRetriever(chunks)
            else:
                self._lexical_index = BM25Retriever(chunks)
        return self._lexical_index

    def index_file(
        self,
        path: str | Path,
        *,
        doc_id: str | None = None,
        auto_save: bool = False,
    ) -> DocumentRecord:
        """Load, chunk, embed, and index a PDF or TXT file from disk."""
        file_path = Path(path)
        try:
            loaded = load_document(file_path, doc_id=doc_id)
        except Exception as exc:
            failed_id = doc_id or generate_doc_id(file_path.name)
            self.store.record_failed_document(
                DocumentRecord(
                    doc_id=failed_id,
                    doc_name=file_path.name,
                    source_path=str(file_path),
                    file_type=file_path.suffix.lstrip(".").lower() or "unknown",
                    status="error",
                    error=str(exc),
                )
            )
            raise

        return self._index_loaded_document(loaded, auto_save=auto_save)

    def index_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        doc_id: str | None = None,
        auto_save: bool = False,
    ) -> DocumentRecord:
        """Load, chunk, embed, and index an uploaded PDF or TXT byte payload."""
        resolved_id = doc_id or generate_doc_id(filename, data)
        persisted_path = filename

        if self.storage_dir is not None and data:
            raw_dir = self.storage_dir / RAW_DOCS_DIRNAME
            raw_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(filename).name
            target_file = raw_dir / f"{resolved_id}_{safe_name}"
            target_file.write_bytes(data)
            persisted_path = str(target_file)

        try:
            loaded = load_bytes(
                data,
                filename=filename,
                source_path=persisted_path,
                doc_id=resolved_id,
            )
        except Exception as exc:
            self.store.record_failed_document(
                DocumentRecord(
                    doc_id=resolved_id,
                    doc_name=filename,
                    source_path=persisted_path,
                    file_type=Path(filename).suffix.lstrip(".").lower() or "unknown",
                    status="error",
                    error=str(exc),
                )
            )
            raise

        return self._index_loaded_document(loaded, auto_save=auto_save)

    def _index_loaded_document(
        self,
        loaded: LoadedDocument,
        *,
        auto_save: bool = False,
    ) -> DocumentRecord:
        chunks = chunk_document(
            loaded,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise RetrievalError(
                f"Document '{loaded.doc_name}' produced 0 chunks after normalization."
            )

        vectors = self.embedder.embed_texts([chunk.text for chunk in chunks])
        record = DocumentRecord(
            doc_id=loaded.doc_id,
            doc_name=loaded.doc_name,
            source_path=loaded.source_path,
            file_type=loaded.file_type,
            status="indexed",
            chunk_count=len(chunks),
            page_count=len(loaded.pages),
        )
        self.store.add_document_chunks(record, chunks, vectors)
        self._invalidate_lexical_index()

        if auto_save and self.storage_dir is not None:
            self.save()

        return record

    def remove_document(self, doc_id: str, *, auto_save: bool = False) -> int:
        """Remove a document and all of its chunks and vectors from the index."""
        record = self.store.get_document(doc_id)
        removed = self.store.remove_document(doc_id)
        self._invalidate_lexical_index()

        # Clean up stored copy if it lives inside our raw_documents cache.
        if record is not None and self.storage_dir is not None:
            raw_dir = (self.storage_dir / RAW_DOCS_DIRNAME).resolve()
            src = Path(record.source_path)
            if src.exists():
                try:
                    if src.resolve().parent == raw_dir:
                        src.unlink(missing_ok=True)
                except OSError:
                    pass

        if auto_save and self.storage_dir is not None:
            self.save()

        return removed

    def rebuild(
        self,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        file_paths: list[str | Path] | None = None,
        auto_save: bool = False,
    ) -> list[DocumentRecord]:
        """Rebuild the entire index (e.g. after chunk_size or chunk_overlap changes)."""
        new_size = self.chunk_size if chunk_size is None else chunk_size
        new_overlap = self.chunk_overlap if chunk_overlap is None else chunk_overlap
        validate_chunk_params(new_size, new_overlap)

        self.chunk_size = new_size
        self.chunk_overlap = new_overlap

        if file_paths is not None:
            sources: list[tuple[str | None, Path]] = [
                (None, Path(p)) for p in file_paths
            ]
        else:
            sources = [
                (rec.doc_id, Path(rec.source_path))
                for rec in self.store.list_documents()
                if rec.status == "indexed"
            ]

        self.store.clear()
        self.store.chunk_size = self.chunk_size
        self.store.chunk_overlap = self.chunk_overlap
        self.store.embedding_model = self.embedder.model_name
        self._invalidate_lexical_index()

        rebuilt_records: list[DocumentRecord] = []
        for doc_id, src_path in sources:
            if not src_path.exists():
                raise RetrievalError(
                    f"Cannot rebuild index: source file '{src_path}' is missing."
                )
            rebuilt_records.append(self.index_file(src_path, doc_id=doc_id, auto_save=False))

        if auto_save and self.storage_dir is not None:
            self.save()

        return rebuilt_records

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        fusion_method: str = "weighted",
        candidate_multiplier: int = 3,
    ) -> list[EvidenceChunk]:
        """Run semantic, keyword, or hybrid search and return ranked EvidenceChunks."""
        validate_retrieval_params(
            mode=mode, top_k=top_k, alpha=alpha, fusion_method=fusion_method
        )
        if not isinstance(query, str) or not query.strip():
            return []
        if self.store.num_chunks == 0:
            return []

        chunks = self.store.chunks
        fetch_k = min(len(chunks), max(top_k, top_k * max(1, candidate_multiplier)))

        sem_results: list[tuple[DocumentChunk, float]] = []
        kw_results: list[tuple[DocumentChunk, float]] = []

        if mode in {"semantic", "hybrid"}:
            query_vec = self.embedder.embed_query(query)
            if query_vec:
                sem_results = semantic_search(
                    query_vec, chunks, self.store.vectors, top_k=fetch_k
                )

        if mode in {"keyword", "hybrid"}:
            lexical = self._get_lexical_index()
            kw_results = lexical.search(query, top_k=fetch_k)

        fused = fuse_results(
            sem_results,
            kw_results,
            mode=mode,
            fusion_method=fusion_method,
            alpha=alpha,
            top_k=top_k,
        )

        return [
            EvidenceChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page=chunk.page,
                text=chunk.text,
                score=round(float(score), 6),
            )
            for chunk, score in fused
        ]

    def list_documents(self) -> list[DocumentRecord]:
        """Return tracked documents for UI display."""
        return self.store.list_documents()

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Return indexed chunks for a specific document."""
        return self.store.get_document_chunks(doc_id)

    def stats(self) -> dict[str, Any]:
        """Return current index statistics."""
        return self.store.stats()

    def save(self, directory: str | Path | None = None) -> Path:
        """Persist the index locally."""
        target = Path(directory) if directory is not None else self.storage_dir
        if target is None:
            raise RetrievalError("No storage directory configured.")
        self.storage_dir = target
        return self.store.save(target)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
        lexical_backend: str = "bm25",
    ) -> IndexingPipeline:
        """Reload a persisted index from disk."""
        store = LocalVectorStore.load(directory)
        resolved_embedder = embedder or SentenceTransformerEmbedder(
            store.embedding_model or DEFAULT_EMBEDDING_MODEL
        )
        pipeline = cls(
            storage_dir=directory,
            embedder=resolved_embedder,
            chunk_size=store.chunk_size,
            chunk_overlap=store.chunk_overlap,
            lexical_backend=lexical_backend,
        )
        pipeline.store = store
        return pipeline

    def clear_storage(self) -> None:
        """Clear in-memory index and remove persisted files if storage_dir exists."""
        self.store.clear()
        self._invalidate_lexical_index()
        if self.storage_dir is not None and self.storage_dir.exists():
            shutil.rmtree(self.storage_dir, ignore_errors=True)
