"""Provide service adapters for the graphical interface."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config.settings import Settings, load_settings
from core.errors import RetrievalError
from core.events import EventLog
from core.state import AgentState, EvidenceChunk
from rag.embeddings import CallableEmbedder, EmbeddingProvider, SentenceTransformerEmbedder
from rag.indexing import IndexingPipeline
from rag.storage import DocumentRecord, LocalVectorStore

FALLBACK_EMBEDDING_MODEL = "kbai-hash-fallback-v1"
_FALLBACK_VECTOR_SIZE = 384
_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def validate_upload(filename: str, content: bytes) -> str | None:
    """Validate an uploaded PDF or text file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        return "Only PDF and TXT files are supported."
    if not content:
        return "The uploaded file is empty."
    if suffix == ".txt":
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return "Text files must use UTF-8 encoding."
        if not text.strip():
            return "Text files cannot contain only whitespace."
    return None


def events_to_dicts(events: EventLog) -> list[dict[str, Any]]:
    """Convert execution events to dictionaries."""
    return events.to_dicts()


class ChatService:
    """Run chat questions through the configured Supervisor."""

    def __init__(
        self,
        settings: Settings | None = None,
        knowledge_base: KnowledgeBaseService | None = None,
    ) -> None:
        """Create a chat service for the supplied settings."""
        self.settings = settings or load_settings()
        self.knowledge_base = knowledge_base or KnowledgeBaseService(settings=self.settings)
        from app.container import build_supervisor

        self._supervisor = build_supervisor(
            self.settings,
            knowledge_base=self.knowledge_base,
        )

    def ask(self, session_id: str, question: str, history: list[dict[str, str]]) -> tuple[AgentState, EventLog]:
        """Run one question and return its state and execution events."""
        state = AgentState(session_id=session_id, question=question, chat_history=list(history))
        return self._supervisor.run(state)


class KnowledgeBaseService:
    """Manage a persistent local knowledge base through IndexingPipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        storage_dir: str | Path | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        """Load a persisted index or prepare a new local index."""
        self.settings = settings or load_settings()
        self.storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else Path(__file__).resolve().parents[1] / "storage" / "knowledge_base"
        )
        self._provided_embedder = embedder
        self._embedder = embedder
        self._pipeline: IndexingPipeline | None = None
        if (self.storage_dir / "index.json").exists():
            self._load_pipeline()

    def list_documents(self) -> list[dict[str, Any]]:
        """Return persisted document records in the shape used by the GUI."""
        if self._pipeline is None:
            return []
        return [
            self._document_dict(record, self._document_size(record))
            for record in self._pipeline.list_documents()
        ]

    def document_names(self) -> list[str]:
        """Return names of indexed or uploaded documents for routing context."""
        return [
            document["name"]
            for document in self.list_documents()
            if document["status"] in {"indexed", "uploaded (not indexed)"}
        ]

    def add_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Parse, chunk, embed, persist, and return one uploaded document."""
        pipeline = self._ensure_pipeline()
        record = pipeline.index_bytes(content, filename, auto_save=False)
        for existing in pipeline.list_documents():
            if existing.doc_name == filename and existing.doc_id != record.doc_id:
                pipeline.remove_document(existing.doc_id, auto_save=False)
        pipeline.save()
        return self._document_dict(record, len(content))

    def remove_document(self, name: str) -> None:
        """Remove every indexed document with the supplied filename."""
        if self._pipeline is None:
            return
        matches = [
            record.doc_id
            for record in self._pipeline.list_documents()
            if record.doc_name == name
        ]
        if not matches:
            return
        for doc_id in matches:
            self._pipeline.remove_document(doc_id, auto_save=False)
        self._pipeline.save()

    def rebuild_index(self, settings: Settings) -> dict[str, int]:
        """Re-chunk and re-index all persisted source files using current settings."""
        self.settings = settings
        self._ensure_pipeline()
        self._rebuild_pipeline()
        return self.counts()

    def counts(self) -> dict[str, int]:
        """Return the indexed document and chunk totals."""
        if self._pipeline is None:
            return {"documents": 0, "chunks": 0}
        return {
            "documents": self._pipeline.store.num_documents,
            "chunks": self._pipeline.store.num_chunks,
        }

    @property
    def embedding_model(self) -> str:
        """Return the embedding model selected for this service."""
        if self._embedder is None:
            return self.settings.embedding_model_name
        return self._embedder.model_name

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        fusion_method: str = "weighted",
    ) -> list[EvidenceChunk]:
        """Adapt the knowledge-base service to RetrieverAgent's search protocol."""
        if self._pipeline is None:
            return []
        return self._pipeline.search(
            query,
            top_k=top_k,
            mode=mode,
            alpha=alpha,
            fusion_method=fusion_method,
        )

    def _ensure_pipeline(self) -> IndexingPipeline:
        """Create an index pipeline after selecting an available embedder."""
        if self._pipeline is None:
            embedder = self._resolve_embedder()
            self._pipeline = IndexingPipeline(
                storage_dir=self.storage_dir,
                embedder=embedder,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        return self._pipeline

    def _load_pipeline(self) -> None:
        """Load persisted vectors and rebuild if model or chunk settings changed."""
        stored = LocalVectorStore.load(self.storage_dir)
        embedder = self._resolve_embedder()
        self._pipeline = IndexingPipeline.load(self.storage_dir, embedder=embedder)
        if (
            stored.embedding_model != embedder.model_name
            or stored.chunk_size != self.settings.chunk_size
            or stored.chunk_overlap != self.settings.chunk_overlap
        ):
            self._rebuild_pipeline()

    def _rebuild_pipeline(self) -> None:
        """Re-index raw sources while retaining their original document names and IDs."""
        if self._pipeline is None:
            return
        previous_records = [
            record
            for record in self._pipeline.list_documents()
            if record.status == "indexed"
        ]
        rebuilt = IndexingPipeline(
            storage_dir=self.storage_dir,
            embedder=self._resolve_embedder(),
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        for record in previous_records:
            source_path = Path(record.source_path)
            if not source_path.exists():
                raise RetrievalError(
                    f"Cannot rebuild index: source file '{source_path}' is missing."
                )
            rebuilt.index_bytes(
                source_path.read_bytes(),
                record.doc_name,
                doc_id=record.doc_id,
                auto_save=False,
            )
        rebuilt.save()
        self._pipeline = rebuilt

    def _resolve_embedder(self) -> EmbeddingProvider:
        """Prefer the configured local model, falling back to deterministic hashing."""
        if self._embedder is not None:
            return self._embedder
        pretrained = SentenceTransformerEmbedder(
            self.settings.embedding_model_name,
            local_files_only=True,
        )
        try:
            probe = pretrained.embed_texts(["local embedding model availability check"])
            if not probe or not probe[0]:
                raise ValueError("The configured embedding model returned no vector.")
        except (RetrievalError, ValueError):
            self._embedder = _hashing_embedder()
        else:
            self._embedder = pretrained
        return self._embedder

    @staticmethod
    def _document_dict(record: DocumentRecord, size_bytes: int) -> dict[str, Any]:
        """Convert a RAG document record to the GUI document shape."""
        return {
            "name": record.doc_name,
            "status": record.status,
            "page_count": record.page_count,
            "chunk_count": record.chunk_count,
            "size_bytes": size_bytes,
            "doc_id": record.doc_id,
            "error": record.error,
        }

    @staticmethod
    def _document_size(record: DocumentRecord) -> int:
        """Return a persisted source file's size when it is available."""
        try:
            return Path(record.source_path).stat().st_size
        except OSError:
            return 0


def _hashing_embedder() -> CallableEmbedder:
    """Build the deterministic local fallback using the existing CallableEmbedder."""
    def encode(texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * _FALLBACK_VECTOR_SIZE
            for token in _TOKEN_PATTERN.findall(text.casefold()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % _FALLBACK_VECTOR_SIZE
                vector[index] += 1.0 if digest[4] & 1 else -1.0
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors

    return CallableEmbedder(encode, model_name=FALLBACK_EMBEDDING_MODEL)


class EvaluationService:
    """Run the configured comparison across the supported evaluation modes."""

    connected: bool = True

    def run_comparison(self, settings: Settings) -> list[dict[str, Any]]:
        """Execute all evaluation modes and return their per-question results."""
        from evaluation.runner import run_comparison

        return run_comparison(settings)
