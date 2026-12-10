"""Provide shared, data-only prompt formatting helpers."""

from collections.abc import Sequence

from core.state import EvidenceChunk


def format_evidence(chunks: Sequence[EvidenceChunk]) -> str:
    """Format evidence with an explicit chunk identifier for each item."""
    if not chunks:
        return "(no evidence)"
    entries = []
    for chunk in chunks:
        page = str(chunk.page) if chunk.page is not None else "N/A"
        entries.append(
            f"[chunk_id: {chunk.chunk_id}; document: {chunk.doc_name}; page: {page}]\n"
            f"{chunk.text}"
        )
    return "\n\n".join(entries)


def format_history(chat_history: Sequence[dict[str, str]]) -> str:
    """Format conversation turns without interpreting their contents."""
    if not chat_history:
        return "(no earlier conversation)"
    return "\n".join(
        f"{turn.get('role', 'user')}: {turn.get('content', '')}"
        for turn in chat_history
    )
