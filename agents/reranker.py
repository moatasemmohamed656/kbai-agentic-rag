"""Reranker agent: re-scores retrieved candidates and keeps a small, ordered evidence set.

Reads ``question`` (plus ``resolved_question`` / ``subquestions`` when present)
and ``candidates``. Returns ``ranked_evidence`` only. The Supervisor applies it
through ``AgentState.merge()``; this agent never mutates the state.

Scoring is a transparent hybrid that needs no model or network:

* BM25 over the candidate pool (exact stem matches, length-normalised)
* IDF-weighted term coverage, with fuzzy credit for near-miss words
* phrase match on adjacent query terms
* document-name match
* the retriever's own score as a small bonus, only where lexical evidence exists
  (this carries whatever vector/semantic signal the retriever had)

An optional ``scorer`` (cross-encoder, embedder, LLM) can be injected. Its score
is blended in, and any failure falls back silently to the lexical score.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from core.base_agent import AgentResult, BaseAgent
from core.errors import ValidationError
from core.state import AgentState, EvidenceChunk

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.10
DEFAULT_RELATIVE_CUTOFF = 0.30
DEFAULT_DUPLICATE_THRESHOLD = 0.85

MAX_SUBQUESTIONS = 4
MAX_SCORED_CHARS = 20_000  # bound the cost of one pathological chunk
SCORE_PRECISION = 4

BM25_K1 = 1.2
BM25_B = 0.75
FUZZY_MIN_SIMILARITY = 0.75
SUBQUESTION_DISCOUNT = 0.9  # a sub-question match counts slightly less than a match on the full question
SCORER_WEIGHT = 0.30

FEATURE_WEIGHTS = {
    "bm25": 0.40,
    "coverage": 0.35,
    "phrase": 0.20,
    "name": 0.05,
}
PRIOR_WEIGHT = 0.15  # max share of the remaining headroom the retriever prior can add
PRIOR_GATE = 0.25  # lexical score at which the prior is fully trusted; below it the prior is scaled down

_ARABIC_DEFINITE_ARTICLE = "ال"

_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")

# Kept local on purpose so this agent does not depend on another member's module.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "its", "of", "on", "or", "the",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
    "should", "would", "could", "will", "about", "tell", "me",
})


class RelevanceScorer(Protocol):
    """Optional semantic scorer. Returns one value in [0, 1] per text, in order."""

    def score(self, question: str, texts: list[str]) -> list[float]: ...


# ---------- Pure helpers (unit-testable without any model) ----------

def normalize_query(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace (Unicode-aware, so Arabic is kept)."""
    return _SPACES.sub(" ", _NON_WORD.sub(" ", text.casefold())).strip()


def stem(token: str) -> str:
    """Very light stemmer so plural and tense variants share one form.

    Handles the Arabic article and common English endings (-ies, -es, -s, -ing, -ed)
    and drops a trailing "e", so "deadline"/"deadlines" and "require"/"required"
    each meet at the same stem. Short words are left alone.
    """
    if token.startswith(_ARABIC_DEFINITE_ARTICLE) and len(token) > len(_ARABIC_DEFINITE_ARTICLE) + 2:
        return token[len(_ARABIC_DEFINITE_ARTICLE):]
    if len(token) <= 3 or not token.isascii():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "ches", "shes", "xes")):
        token = token[:-2]
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            token = token[: -len(suffix)]
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Normalise text and return stemmed tokens, keeping order and duplicates."""
    return [stem(token) for token in normalize_query(text).split()]


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens without stopwords or single characters (order preserved)."""
    return [
        stem(token)
        for token in normalize_query(text).split()
        if len(token) > 1 and token not in STOPWORDS
    ]


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


def _char_bigrams(word: str) -> set[str]:
    padded = f" {word} "
    return {padded[i : i + 2] for i in range(len(padded) - 1)}


def dice_similarity(a: str, b: str) -> float:
    """Dice coefficient on character bigrams: 1.0 for equal words, near 0 for unrelated ones."""
    if a == b:
        return 1.0
    grams_a, grams_b = _char_bigrams(a), _char_bigrams(b)
    return 2 * len(grams_a & grams_b) / (len(grams_a) + len(grams_b))


def safe_float(value: object, default: float = 0.0) -> float:
    """Return a finite float, or ``default`` for NaN, inf, bools, and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value) if math.isfinite(value) else default


def build_idf(documents: list[set[str]]) -> dict[str, float]:
    """Smoothed (always positive) IDF computed over the candidate pool."""
    total = len(documents)
    frequency: dict[str, int] = {}
    for document in documents:
        for term in document:
            frequency[term] = frequency.get(term, 0) + 1
    return {
        term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
        for term, count in frequency.items()
    }


def normalize_prior(scores: list[float]) -> list[float]:
    """Min-max scale retriever scores to [0, 1]. Returns zeros when they carry no signal."""
    low, high = min(scores), max(scores)
    if high - low < 1e-12:
        return [0.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard overlap of two token sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class _PreparedChunk:
    """Tokenised view of one chunk; computed once and reused for every query."""

    def __init__(self, chunk: EvidenceChunk) -> None:
        text = chunk.text[:MAX_SCORED_CHARS]
        self.all_tokens = tokenize(text)
        self.content = content_tokens(text)
        self.term_counts: dict[str, int] = {}
        for token in self.all_tokens:
            self.term_counts[token] = self.term_counts.get(token, 0) + 1
        self.terms = set(self.term_counts)
        self.content_set = set(self.content)
        self.bigrams = _bigrams(self.content)
        self.name_terms = set(content_tokens(chunk.doc_name)) if isinstance(chunk.doc_name, str) else set()


def bm25_score(query_terms: list[str], chunk: _PreparedChunk, idf: dict[str, float], avg_len: float) -> float:
    """BM25 normalised by its per-term ceiling, so the result is in [0, 1)."""
    if not query_terms:
        return 0.0
    length_norm = 1.0 - BM25_B + BM25_B * (len(chunk.all_tokens) / avg_len if avg_len else 1.0)
    achieved = ceiling = 0.0
    for term in query_terms:
        weight = idf.get(term, 0.0)
        ceiling += weight * (BM25_K1 + 1.0)
        count = chunk.term_counts.get(term, 0)
        if count:
            achieved += weight * count * (BM25_K1 + 1.0) / (count + BM25_K1 * length_norm)
    return achieved / ceiling if ceiling else 0.0


def coverage_score(query_terms: list[str], chunk: _PreparedChunk, idf: dict[str, float]) -> float:
    """IDF-weighted share of query terms found, with partial credit for near-miss words."""
    achieved = total = 0.0
    for term in query_terms:
        weight = idf.get(term) or 1e-6  # a term absent from every candidate still counts as "not covered"
        total += weight
        if term in chunk.terms:
            achieved += weight
            continue
        best = max((dice_similarity(term, other) for other in chunk.terms), default=0.0)
        if best >= FUZZY_MIN_SIMILARITY:
            achieved += weight * best
    return achieved / total if total else 0.0


def phrase_score(query_terms: list[str], chunk: _PreparedChunk) -> float | None:
    """Share of adjacent query-term pairs that also appear adjacent in the chunk.

    Returns None when the query has fewer than two content terms (feature not applicable).
    """
    query_pairs = _bigrams(query_terms)
    if not query_pairs:
        return None
    return len(query_pairs & chunk.bigrams) / len(query_pairs)


def name_score(query_terms: list[str], chunk: _PreparedChunk) -> float | None:
    """Share of query terms found in the document name. None when there is no name."""
    if not chunk.name_terms or not query_terms:
        return None
    unique = set(query_terms)
    return len(unique & chunk.name_terms) / len(unique)


def combine_features(features: dict[str, float | None]) -> float:
    """Weighted mean over the features that apply; inapplicable (None) features are skipped."""
    active = {name: value for name, value in features.items() if value is not None}
    total_weight = sum(FEATURE_WEIGHTS[name] for name in active)
    if not total_weight:
        return 0.0
    return sum(FEATURE_WEIGHTS[name] * value for name, value in active.items()) / total_weight


def apply_prior(lexical: float, prior: float | None) -> float:
    """Add the retriever prior as a bonus that only works where lexical evidence exists.

    The bonus never lowers a score and is zero when a chunk has no lexical match, so the
    prior alone can never make an irrelevant chunk pass the relevance gate.
    """
    if not prior:
        return lexical
    gate = min(1.0, lexical / PRIOR_GATE)
    return lexical + PRIOR_WEIGHT * prior * gate * (1.0 - lexical)


def select_ranked(
    scored: list[tuple[float, float, int, EvidenceChunk, set[str]]],
    top_k: int,
    min_score: float,
    relative_cutoff: float,
    duplicate_threshold: float,
) -> list[tuple[float, EvidenceChunk]]:
    """Order by score, drop weak and near-duplicate chunks, and keep at most ``top_k``.

    ``scored`` items are (relevance, retriever_score, original_index, chunk, token_set).
    Ties break on the retriever score, then on the original candidate order.
    """
    ordered = sorted(scored, key=lambda item: (-item[0], -item[1], item[2]))
    if not ordered or ordered[0][0] < min_score:
        return []
    floor = max(min_score, ordered[0][0] * relative_cutoff)

    kept: list[tuple[float, EvidenceChunk]] = []
    kept_tokens: list[set[str]] = []
    for relevance, _prior, _index, chunk, tokens in ordered:
        if relevance < floor:
            break
        if any(jaccard(tokens, seen) >= duplicate_threshold for seen in kept_tokens):
            continue
        kept.append((relevance, chunk))
        kept_tokens.append(tokens)
        if len(kept) == top_k:
            break
    return kept


def is_valid_chunk(chunk: object) -> bool:
    """A usable candidate is an EvidenceChunk with a non-blank id and non-blank text."""
    return (
        isinstance(chunk, EvidenceChunk)
        and isinstance(chunk.chunk_id, str)
        and bool(chunk.chunk_id.strip())
        and isinstance(chunk.text, str)
        and bool(chunk.text.strip())
    )


# ---------- Agent ----------

class RerankerAgent(BaseAgent):
    """Ranks candidate evidence and returns a small, scored subset.

    Returns updates only. The Supervisor applies ``ranked_evidence`` through
    AgentState.merge(). Each returned chunk is a copy of its candidate with only
    ``score`` replaced by the relevance score, so ``chunk_id``, ``doc_id``,
    ``doc_name``, ``page`` and ``text`` are preserved exactly.
    """

    name = "reranker"

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        relative_cutoff: float = DEFAULT_RELATIVE_CUTOFF,
        duplicate_threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
        scorer: RelevanceScorer | None = None,
    ) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        for label, value in (
            ("min_score", min_score),
            ("relative_cutoff", relative_cutoff),
            ("duplicate_threshold", duplicate_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be between 0 and 1")
        self._top_k = top_k
        self._min_score = min_score
        self._relative_cutoff = relative_cutoff
        self._duplicate_threshold = duplicate_threshold
        self._scorer = scorer

    def run(self, state: AgentState) -> AgentResult:
        raw = state.candidates
        if raw is None:
            raw = []
        if not isinstance(raw, (list, tuple)):
            raise ValidationError("candidates must be a list of EvidenceChunk")

        valid = self._dedupe_by_id([chunk for chunk in raw if is_valid_chunk(chunk)])
        skipped = len(raw) - len(valid)

        if not valid:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary=f"Insufficient candidates: 0 usable of {len(raw)} received.",
            )

        queries = self._queries(state)
        if not queries:
            # No question to rank against: keep the retriever's order and scores rather than invent relevance.
            ordered = sorted(enumerate(valid), key=lambda pair: (-safe_float(pair[1].score), pair[0]))
            kept = [replace(chunk) for _, chunk in ordered[: self._top_k]]
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": kept},
                decision_summary=(
                    f"Evidence ranked by retriever score only (no usable question): "
                    f"{len(kept)} of {len(valid)} candidates."
                ),
            )

        scores, scorer_used = self._relevance(queries, valid)
        scored = [
            (scores[i], safe_float(chunk.score), i, chunk, set(content_tokens(chunk.text[:MAX_SCORED_CHARS])))
            for i, chunk in enumerate(valid)
        ]
        kept = select_ranked(scored, self._top_k, self._min_score, self._relative_cutoff, self._duplicate_threshold)

        if not kept:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary=(
                    f"Insufficient candidates: none of {len(valid)} scored above "
                    f"{self._min_score:.2f} (best {max(scores):.2f})."
                ),
            )

        ranked = [replace(chunk, score=round(relevance, SCORE_PRECISION)) for relevance, chunk in kept]
        method = "lexical+scorer" if scorer_used else "lexical"
        note = f", skipped {skipped} invalid/duplicate" if skipped else ""
        return AgentResult(
            agent_name=self.name,
            output={"ranked_evidence": ranked},
            decision_summary=(
                f"Evidence ranked via {method}: kept {len(ranked)} of {len(valid)} candidates, "
                f"top score {ranked[0].score:.2f}{note}."
            ),
        )

    # ---------- internals ----------

    @staticmethod
    def _dedupe_by_id(chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
        """Keep the first occurrence of each chunk_id (retriever order is the tie-breaker)."""
        seen: set[str] = set()
        unique: list[EvidenceChunk] = []
        for chunk in chunks:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                unique.append(chunk)
        return unique

    @staticmethod
    def _queries(state: AgentState) -> list[str]:
        """Main question first, then sub-questions. Blank or non-string values are dropped."""
        # getattr: older AgentState versions (before the Query Rewriter merged) have no resolved_question.
        resolved = getattr(state, "resolved_question", None)
        main = resolved if isinstance(resolved, str) and resolved.strip() else state.question
        queries = [main] if isinstance(main, str) and content_tokens(main) else []
        raw_subquestions = getattr(state, "subquestions", None)
        subquestions = raw_subquestions if isinstance(raw_subquestions, list) else []
        for item in subquestions[:MAX_SUBQUESTIONS]:
            if isinstance(item, str) and content_tokens(item):
                queries.append(item)
        return queries

    def _relevance(self, queries: list[str], chunks: list[EvidenceChunk]) -> tuple[list[float], bool]:
        """Return one relevance score in [0, 1] per chunk, and whether the optional scorer contributed."""
        prepared = [_PreparedChunk(chunk) for chunk in chunks]
        idf = build_idf([item.terms for item in prepared])
        avg_len = sum(len(item.all_tokens) for item in prepared) / len(prepared)
        priors = normalize_prior([safe_float(chunk.score) for chunk in chunks])
        query_terms = [content_tokens(query) for query in queries]

        lexical: list[float] = []
        for item, prior in zip(prepared, priors):
            per_query: list[float] = []
            for position, terms in enumerate(query_terms):
                features = {
                    "bm25": bm25_score(terms, item, idf, avg_len),
                    "coverage": coverage_score(terms, item, idf),
                    "phrase": phrase_score(terms, item),
                    "name": name_score(terms, item),
                }
                value = apply_prior(combine_features(features), prior)
                per_query.append(value if position == 0 else value * SUBQUESTION_DISCOUNT)
            lexical.append(min(1.0, max(per_query)))

        external = self._external_scores(queries[0], chunks)
        if external is None:
            return lexical, False
        blended = [(1 - SCORER_WEIGHT) * lex + SCORER_WEIGHT * ext for lex, ext in zip(lexical, external)]
        return blended, True

    def _external_scores(self, question: str, chunks: list[EvidenceChunk]) -> list[float] | None:
        """Call the optional scorer. Any failure or malformed output means 'not used'."""
        if self._scorer is None:
            return None
        try:
            values = self._scorer.score(question, [chunk.text for chunk in chunks])
            if not isinstance(values, (list, tuple)) or len(values) != len(chunks):
                return None
            return [min(1.0, max(0.0, safe_float(value))) for value in values]
        except Exception:
            # A model failure must not stop the pipeline; lexical scoring is still valid.
            return None
