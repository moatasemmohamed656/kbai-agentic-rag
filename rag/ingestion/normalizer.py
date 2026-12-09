"""Text normalization utilities for document ingestion."""

from __future__ import annotations

import re

_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_ANY_SPACE = re.compile(r"\s+")


def normalize_whitespace(text: str, *, preserve_paragraphs: bool = True) -> str:
    """Normalize line endings and collapse excess whitespace in extracted text.

    Args:
        text: Raw extracted text.
        preserve_paragraphs: When True, single/double newlines are preserved as
            line/paragraph separators while horizontal whitespace is collapsed.
            When False, all whitespace runs are collapsed to a single space.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    if not preserve_paragraphs:
        return _ANY_SPACE.sub(" ", cleaned).strip()

    lines = [_HORIZONTAL_SPACE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE.sub("\n\n", joined)
    return joined.strip()


def is_effectively_empty(text: str | None) -> bool:
    """Return True if text is None or contains only whitespace."""
    return not text or not text.strip()
