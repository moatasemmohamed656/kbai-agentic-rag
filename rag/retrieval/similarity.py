"""Manual cosine similarity and Top-K dense vector search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.errors import ValidationError
from rag.ingestion.chunker import DocumentChunk


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity manually between two vectors.

    Returns 0.0 for empty inputs or zero vectors instead of raising or returning NaN.
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValidationError("cosine_similarity expects 1D vectors.")

    if a.size == 0 or b.size == 0:
        return 0.0

    if a.size != b.size:
        raise ValidationError(
            f"Vector dimension mismatch: {a.size} != {b.size}."
        )

    norm_a = float(np.sqrt(np.dot(a, a)))
    norm_b = float(np.sqrt(np.dot(b, b)))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def batch_cosine_similarity(
    query_vector: Sequence[float] | np.ndarray,
    matrix: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between a query vector and every row of matrix (N, D)."""
    if matrix.size == 0 or matrix.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)

    if matrix.ndim != 2:
        raise ValidationError("matrix must be a 2D array of shape (N, D).")

    q = np.asarray(query_vector, dtype=np.float64)
    if q.ndim != 1:
        raise ValidationError("query_vector must be a 1D vector.")

    if q.size == 0:
        return np.zeros((matrix.shape[0],), dtype=np.float64)

    if q.size != matrix.shape[1]:
        raise ValidationError(
            f"Query vector dimension ({q.size}) does not match index dimension ({matrix.shape[1]})."
        )

    q_norm = float(np.sqrt(np.dot(q, q)))
    if q_norm == 0.0:
        return np.zeros((matrix.shape[0],), dtype=np.float64)

    mat = np.asarray(matrix, dtype=np.float64)
    row_norms = np.sqrt(np.sum(mat * mat, axis=1))
    dots = mat @ q

    scores = np.zeros((mat.shape[0],), dtype=np.float64)
    nonzero_mask = row_norms > 0.0
    scores[nonzero_mask] = dots[nonzero_mask] / (q_norm * row_norms[nonzero_mask])
    return scores


def semantic_search(
    query_vector: Sequence[float] | np.ndarray,
    chunks: Sequence[DocumentChunk],
    matrix: np.ndarray,
    *,
    top_k: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Rank chunks manually by cosine similarity and return the Top-K results."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValidationError("top_k must be a positive integer.")

    if not chunks or matrix.size == 0 or len(query_vector) == 0:
        return []

    if len(chunks) != matrix.shape[0]:
        raise ValidationError(
            f"Chunk count ({len(chunks)}) does not match vector rows ({matrix.shape[0]})."
        )

    scores = batch_cosine_similarity(query_vector, matrix)
    if scores.size == 0:
        return []

    # Sort descending by score; break ties by original index ascending.
    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda idx: (-float(scores[idx]), idx),
    )[:top_k]

    return [(chunks[idx], float(scores[idx])) for idx in ranked_indices]
