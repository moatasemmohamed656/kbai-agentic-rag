"""Document ingestion package: loading, normalization, and chunking."""

from rag.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunk,
    chunk_document,
    chunk_text,
    validate_chunk_params,
)
from rag.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    DocumentPage,
    LoadedDocument,
    generate_doc_id,
    load_bytes,
    load_document,
)
from rag.ingestion.normalizer import is_effectively_empty, normalize_whitespace

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DocumentChunk",
    "DocumentPage",
    "LoadedDocument",
    "SUPPORTED_EXTENSIONS",
    "chunk_document",
    "chunk_text",
    "generate_doc_id",
    "is_effectively_empty",
    "load_bytes",
    "load_document",
    "normalize_whitespace",
    "validate_chunk_params",
]
