"""Overlapping text chunking utilities with metadata preservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.errors import ValidationError
from rag.ingestion.loaders import LoadedDocument
from rag.ingestion.normalizer import normalize_whitespace

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


@dataclass(frozen=True)
class DocumentChunk:
    """Represents one indexed text chunk with preserved provenance metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page: int | None
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValidationError("chunk_size must be a positive integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValidationError("chunk_overlap must be a non-negative integer.")
    if chunk_overlap >= chunk_size:
        raise ValidationError("chunk_overlap must be strictly smaller than chunk_size.")


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[tuple[str, int, int]]:
    """Split text into overlapping character windows aligned to whitespace when possible.

    Returns a list of (chunk_text, start_char, end_char) tuples.
    """
    validate_chunk_params(chunk_size, chunk_overlap)
    normalized = normalize_whitespace(text)
    if not normalized:
        return []

    n = len(normalized)
    if n <= chunk_size:
        return [(normalized, 0, n)]

    chunks: list[tuple[str, int, int]] = []
    start = 0

    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end

        if hard_end < n:
            # Prefer snapping back to a whitespace/newline boundary in the second half.
            min_boundary = start + max(1, (hard_end - start) // 2)
            split_at = _find_split_boundary(normalized, min_boundary, hard_end)
            if split_at > start:
                end = split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append((piece, start, end))

        if end >= n:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Advance past leading whitespace so the next chunk starts cleanly on a token.
        while next_start < end and normalized[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _find_split_boundary(text: str, min_pos: int, max_pos: int) -> int:
    """Find the rightmost whitespace or newline boundary in [min_pos, max_pos]."""
    nl = text.rfind("\n", min_pos, max_pos)
    if nl > min_pos:
        return nl
    space = text.rfind(" ", min_pos, max_pos)
    if space > min_pos:
        return space
    return max_pos


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Chunk all pages of a LoadedDocument while preserving doc_id, chunk_id, and page."""
    validate_chunk_params(chunk_size, chunk_overlap)

    result: list[DocumentChunk] = []
    global_index = 0

    for page in document.pages:
        windows = chunk_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        page_label = str(page.page_number) if page.page_number is not None else "0"
        for text_piece, start_char, end_char in windows:
            chunk_id = f"{document.doc_id}::p{page_label}::c{global_index}"
            metadata = {
                "doc_id": document.doc_id,
                "doc_name": document.doc_name,
                "page": page.page_number,
                "chunk_index": global_index,
                "file_type": document.file_type,
                "source_path": document.source_path,
                "start_char": start_char,
                "end_char": end_char,
            }
            result.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    doc_name=document.doc_name,
                    page=page.page_number,
                    chunk_index=global_index,
                    text=text_piece,
                    start_char=start_char,
                    end_char=end_char,
                    metadata=metadata,
                )
            )
            global_index += 1

    return result
