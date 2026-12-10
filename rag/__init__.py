"""RAG infrastructure package: ingestion, embeddings, storage, retrieval, and indexing."""

from rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    CallableEmbedder,
    EmbeddingProvider,
    SentenceTransformerEmbedder,
)
from rag.indexing import IndexingPipeline
from rag.storage import DocumentRecord, LocalVectorStore

__all__ = [
    "CallableEmbedder",
    "DEFAULT_EMBEDDING_MODEL",
    "DocumentRecord",
    "EmbeddingProvider",
    "IndexingPipeline",
    "LocalVectorStore",
    "SentenceTransformerEmbedder",
]
