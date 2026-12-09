"""Retrieval package: similarity, lexical search, and hybrid fusion."""

from rag.retrieval.fusion import (
    VALID_FUSION_METHODS,
    VALID_RETRIEVAL_MODES,
    fuse_results,
    min_max_normalize,
    reciprocal_rank_fusion,
    validate_retrieval_params,
    weighted_score_fusion,
)
from rag.retrieval.lexical import BM25Retriever, TFIDFRetriever, tokenize
from rag.retrieval.similarity import (
    batch_cosine_similarity,
    cosine_similarity,
    semantic_search,
)

__all__ = [
    "BM25Retriever",
    "TFIDFRetriever",
    "VALID_FUSION_METHODS",
    "VALID_RETRIEVAL_MODES",
    "batch_cosine_similarity",
    "cosine_similarity",
    "fuse_results",
    "min_max_normalize",
    "reciprocal_rank_fusion",
    "semantic_search",
    "tokenize",
    "validate_retrieval_params",
    "weighted_score_fusion",
]
