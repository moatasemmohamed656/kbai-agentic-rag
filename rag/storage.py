"""Local vector, text, and metadata storage with save/reload and deletion."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.errors import RetrievalError, ValidationError
from rag.ingestion.chunker import DocumentChunk

INDEX_METADATA_FILE = "index.json"
INDEX_VECTORS_FILE = "vectors.npy"
INDEX_FORMAT_VERSION = 1


@dataclass
class DocumentRecord:
    """Tracks document-level indexing state and metadata for the knowledge base."""

    doc_id: str
    doc_name: str
    source_path: str
    file_type: str
    status: str = "indexed"
    chunk_count: int = 0
    page_count: int = 0
    indexed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    error: str | None = None


class LocalVectorStore:
    """Stores chunk texts, metadata, and dense vectors locally on disk."""

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        embedding_model: str = "",
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._documents: dict[str, DocumentRecord] = {}
        self._chunks: list[DocumentChunk] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)

    @property
    def num_documents(self) -> int:
        """Return total tracked documents in the store."""
        return len(self._documents)

    @property
    def num_chunks(self) -> int:
        """Return total indexed chunks in the store."""
        return len(self._chunks)

    @property
    def dimension(self) -> int:
        """Return vector dimensionality, or 0 when no vectors are stored."""
        if self._vectors.ndim != 2 or self._vectors.shape[0] == 0:
            return 0
        return int(self._vectors.shape[1])

    @property
    def chunks(self) -> list[DocumentChunk]:
        """Return a shallow copy of stored chunks in index order."""
        return list(self._chunks)

    @property
    def vectors(self) -> np.ndarray:
        """Return a read-only view/copy of the stored embedding matrix (N, D)."""
        return self._vectors.copy()

    def list_documents(self) -> list[DocumentRecord]:
        """Return all document records sorted by document name."""
        return sorted(self._documents.values(), key=lambda rec: rec.doc_name.lower())

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Return a single document record by ID if present."""
        return self._documents.get(doc_id)

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Return all stored chunks belonging to the given document ID."""
        return [chunk for chunk in self._chunks if chunk.doc_id == doc_id]

    def add_document_chunks(
        self,
        record: DocumentRecord,
        chunks: list[DocumentChunk],
        vectors: list[list[float]] | np.ndarray,
    ) -> None:
        """Insert or replace chunks and vectors for one document."""
        if not chunks:
            raise ValidationError(f"Cannot index document '{record.doc_name}' with 0 chunks.")

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValidationError(
                f"Vector count ({matrix.shape[0] if matrix.ndim >= 1 else 0}) "
                f"does not match chunk count ({len(chunks)})."
            )
        if matrix.shape[1] == 0:
            raise ValidationError("Embedding vectors must have non-zero dimensionality.")

        if self.dimension > 0 and matrix.shape[1] != self.dimension:
            raise RetrievalError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {matrix.shape[1]}."
            )

        # Remove any stale chunks for the same doc_id before appending.
        if record.doc_id in self._documents:
            self.remove_document(record.doc_id)

        record.chunk_count = len(chunks)
        record.status = "indexed"
        record.error = None
        self._documents[record.doc_id] = record
        self._chunks.extend(chunks)

        if self._vectors.size == 0:
            self._vectors = matrix.copy()
        else:
            self._vectors = np.vstack([self._vectors, matrix])

    def record_failed_document(self, record: DocumentRecord) -> None:
        """Record a failed document entry (without chunks) for GUI inspection."""
        record.status = "error"
        record.chunk_count = 0
        self._documents[record.doc_id] = record

    def remove_document(self, doc_id: str) -> int:
        """Remove a document and all of its indexed chunks and vectors.

        Returns the number of chunks removed.
        """
        if doc_id not in self._documents and not any(c.doc_id == doc_id for c in self._chunks):
            return 0

        self._documents.pop(doc_id, None)
        keep_indices = [idx for idx, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id]
        removed = len(self._chunks) - len(keep_indices)

        if removed == 0:
            return 0

        if not keep_indices:
            self._chunks = []
            self._vectors = np.empty((0, 0), dtype=np.float32)
        else:
            self._chunks = [self._chunks[idx] for idx in keep_indices]
            self._vectors = self._vectors[keep_indices]

        return removed

    def clear(self) -> None:
        """Remove all documents, chunks, and vectors from memory."""
        self._documents.clear()
        self._chunks.clear()
        self._vectors = np.empty((0, 0), dtype=np.float32)

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for UI display."""
        return {
            "num_documents": self.num_documents,
            "num_chunks": self.num_chunks,
            "dimension": self.dimension,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

    def save(self, directory: str | Path | None = None) -> Path:
        """Persist chunks, document metadata, and vectors to a local directory."""
        target = Path(directory) if directory is not None else self.storage_dir
        if target is None:
            raise RetrievalError("No storage directory configured for saving index.")

        target.mkdir(parents=True, exist_ok=True)
        meta_path = target / INDEX_METADATA_FILE
        vec_path = target / INDEX_VECTORS_FILE

        payload = {
            "version": INDEX_FORMAT_VERSION,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "dimension": self.dimension,
            "documents": {doc_id: asdict(rec) for doc_id, rec in self._documents.items()},
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(vec_path, self._vectors)
        self.storage_dir = target
        return target

    @classmethod
    def load(cls, directory: str | Path) -> LocalVectorStore:
        """Load a previously saved vector store from a local directory."""
        target = Path(directory)
        meta_path = target / INDEX_METADATA_FILE
        vec_path = target / INDEX_VECTORS_FILE

        if not meta_path.exists():
            raise RetrievalError(f"Index metadata file not found in '{target}'.")

        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(f"Failed to read index metadata: {exc}") from exc

        store = cls(
            storage_dir=target,
            embedding_model=str(payload.get("embedding_model", "")),
            chunk_size=int(payload.get("chunk_size", 800)),
            chunk_overlap=int(payload.get("chunk_overlap", 120)),
        )

        raw_docs = payload.get("documents", {})
        for doc_id, rec_data in raw_docs.items():
            store._documents[doc_id] = DocumentRecord(**rec_data)

        raw_chunks = payload.get("chunks", [])
        store._chunks = [DocumentChunk(**chunk_data) for chunk_data in raw_chunks]

        if store._chunks:
            if not vec_path.exists():
                raise RetrievalError(f"Index vectors file '{vec_path}' is missing.")
            vectors = np.load(vec_path, allow_pickle=False)
            if vectors.ndim != 2 or vectors.shape[0] != len(store._chunks):
                raise RetrievalError(
                    "Corrupted index: stored vector count does not match chunk count."
                )
            store._vectors = vectors.astype(np.float32, copy=False)
        else:
            store._vectors = np.empty((0, 0), dtype=np.float32)

        return store
