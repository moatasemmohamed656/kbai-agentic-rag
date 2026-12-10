"""Manual score normalization and hybrid retrieval fusion utilities."""

from __future__ import annotations

from collections.abc import Sequence

from core.errors import ValidationError
from rag.ingestion.chunker import DocumentChunk

VALID_RETRIEVAL_MODES = frozenset({"semantic", "keyword", "hybrid"})
VALID_FUSION_METHODS = frozenset({"weighted", "rrf"})


def validate_retrieval_params(
    *,
    mode: str = "hybrid",
    top_k: int = 5,
    alpha: float = 0.6,
    fusion_method: str = "weighted",
) -> None:
    """Validate retrieval mode, top_k, hybrid alpha weight, and fusion method."""
    if mode not in VALID_RETRIEVAL_MODES:
        allowed = ", ".join(sorted(VALID_RETRIEVAL_MODES))
        raise ValidationError(f"Invalid retrieval mode '{mode}'. Must be one of: {allowed}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValidationError("top_k must be a positive integer.")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 <= float(alpha) <= 1.0):
        raise ValidationError("alpha must be a number in [0.0, 1.0].")
    if fusion_method not in VALID_FUSION_METHODS:
        allowed = ", ".join(sorted(VALID_FUSION_METHODS))
        raise ValidationError(
            f"Invalid fusion_method '{fusion_method}'. Must be one of: {allowed}."
        )


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Normalize a mapping of chunk_id -> score into [0.0, 1.0].

    Handles empty mappings and degenerate cases where all scores are equal.
    """
    if not scores:
        return {}

    values = list(scores.values())
    min_val = min(values)
    max_val = max(values)

    if max_val == min_val:
        fill = 1.0 if max_val > 0.0 else 0.0
        return {key: fill for key in scores}

    span = max_val - min_val
    return {key: (val - min_val) / span for key, val in scores.items()}


def weighted_score_fusion(
    semantic_results: Sequence[tuple[DocumentChunk, float]],
    keyword_results: Sequence[tuple[DocumentChunk, float]],
    *,
    alpha: float = 0.6,
    top_k: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Combine semantic and keyword rankings via min-max normalized weighted sum."""
    validate_retrieval_params(mode="hybrid", top_k=top_k, alpha=alpha, fusion_method="weighted")

    if not semantic_results and not keyword_results:
        return []

    chunk_map: dict[str, DocumentChunk] = {}
    sem_raw: dict[str, float] = {}
    kw_raw: dict[str, float] = {}

    for chunk, score in semantic_results:
        chunk_map[chunk.chunk_id] = chunk
        if chunk.chunk_id not in sem_raw or score > sem_raw[chunk.chunk_id]:
            sem_raw[chunk.chunk_id] = float(score)

    for chunk, score in keyword_results:
        chunk_map[chunk.chunk_id] = chunk
        if chunk.chunk_id not in kw_raw or score > kw_raw[chunk.chunk_id]:
            kw_raw[chunk.chunk_id] = float(score)

    sem_norm = min_max_normalize(sem_raw)
    kw_norm = min_max_normalize(kw_raw)

    fused: list[tuple[DocumentChunk, float]] = []
    for chunk_id, chunk in chunk_map.items():
        s_score = sem_norm.get(chunk_id, 0.0)
        k_score = kw_norm.get(chunk_id, 0.0)
        combined = float(alpha) * s_score + (1.0 - float(alpha)) * k_score
        fused.append((chunk, combined))

    fused.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return fused[:top_k]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[tuple[DocumentChunk, float]]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Combine multiple ranked lists via Reciprocal Rank Fusion (RRF)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValidationError("RRF constant k must be a positive integer.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValidationError("top_k must be a positive integer.")

    chunk_map: dict[str, DocumentChunk] = {}
    rrf_scores: dict[str, float] = {}

    for ranked_list in result_lists:
        seen_in_list: set[str] = set()
        for rank, (chunk, _score) in enumerate(ranked_list, start=1):
            if chunk.chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk.chunk_id)
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank))

    if not rrf_scores:
        return []

    ranked = sorted(
        ((chunk_map[cid], score) for cid, score in rrf_scores.items()),
        key=lambda item: (-item[1], item[0].chunk_id),
    )
    return ranked[:top_k]


def fuse_results(
    semantic_results: Sequence[tuple[DocumentChunk, float]],
    keyword_results: Sequence[tuple[DocumentChunk, float]],
    *,
    mode: str = "hybrid",
    fusion_method: str = "weighted",
    alpha: float = 0.6,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Dispatch retrieval results according to mode ('semantic', 'keyword', 'hybrid')."""
    validate_retrieval_params(
        mode=mode, top_k=top_k, alpha=alpha, fusion_method=fusion_method
    )

    if mode == "semantic":
        deduped = _dedupe_ranked(semantic_results)
        return deduped[:top_k]

    if mode == "keyword":
        deduped = _dedupe_ranked(keyword_results)
        return deduped[:top_k]

    if fusion_method == "rrf":
        return reciprocal_rank_fusion(
            [semantic_results, keyword_results], k=rrf_k, top_k=top_k
        )
    return weighted_score_fusion(
        semantic_results, keyword_results, alpha=alpha, top_k=top_k
    )


def _dedupe_ranked(
    results: Sequence[tuple[DocumentChunk, float]],
) -> list[tuple[DocumentChunk, float]]:
    """Deduplicate ranked results by chunk_id while keeping the highest score."""
    best: dict[str, tuple[DocumentChunk, float]] = {}
    for chunk, score in results:
        existing = best.get(chunk.chunk_id)
        if existing is None or float(score) > existing[1]:
            best[chunk.chunk_id] = (chunk, float(score))
    return sorted(best.values(), key=lambda item: (-item[1], item[0].chunk_id))
