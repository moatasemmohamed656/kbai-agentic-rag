"""Rank retrieved evidence chunks with lexical and optional semantic scoring."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from core.base_agent import AgentResult, BaseAgent
from core.errors import ValidationError
from core.state import AgentState, EvidenceChunk
from core.validation import require_keys


class SemanticScorer(Protocol):
    """Optional one-call semantic scoring interface used by tests and adapters."""

    def score(self, question: str, texts: list[str]) -> list[float] | Any: ...


class RerankerLLM(Protocol):
    """Optional JSON-generation interface for Gemini-compatible reranking."""

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]: ...


_WORD = re.compile(r"[^\w]+", re.UNICODE)
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "how", "i", "in",
    "is", "it", "its", "of", "on", "or", "our", "she", "that", "the",
    "their", "there", "these", "they", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
})
_ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")


def safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a finite numeric value to float, otherwise return default."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    result = float(value)
    return result if math.isfinite(result) else default


def stem(word: str) -> str:
    """Apply a small deterministic stemmer for English and pass Unicode text through."""
    lowered = word.casefold()
    if any("\u0600" <= char <= "\u06ff" for char in lowered):
        return _ARABIC_DIACRITICS.sub("", lowered)
    if lowered in {"require", "required", "requiring"}:
        return "requir"
    if lowered in {"class", "classes"}:
        return "class"
    if len(lowered) <= 3:
        if lowered in {"bus", "is", "thesis"}:
            return lowered
        return lowered
    if lowered.endswith("ies") and len(lowered) > 4:
        result = lowered[:-3] + "y"
    elif lowered.endswith("sses"):
        result = lowered[:-2]
    elif lowered.endswith("s") and not lowered.endswith(("ss", "us", "is")):
        result = lowered[:-1]
    elif lowered.endswith("ing") and len(lowered) > 5:
        result = lowered[:-3]
        if result.endswith(("mm", "tt", "pp")):
            result = result[:-1]
    elif lowered.endswith("ed") and len(lowered) > 4:
        result = lowered[:-2]
    elif lowered.endswith("ly") and len(lowered) > 4:
        result = lowered[:-2]
    else:
        result = lowered
    return result if len(result) > 1 else lowered


def content_tokens(text: str) -> list[str]:
    """Return de-duplicated, lowercased content terms."""
    if not isinstance(text, str):
        return []
    if len(text) > 50_000:
        text = text[:50_000]
    text = _ARABIC_DIACRITICS.sub("", text)
    words = [word for word in _WORD.sub(" ", text.casefold()).split() if word]
    tokens: list[str] = []
    seen: set[str] = set()
    for word in words:
        if word in _STOPWORDS:
            continue
        stemmed = stem(word)
        if stemmed not in seen:
            seen.add(stemmed)
            tokens.append(stemmed)
    return tokens


def dice_similarity(left: str, right: str) -> float:
    """Measure character-bigram similarity between two strings."""
    left = left.casefold().strip()
    right = right.casefold().strip()
    if left == right:
        return 1.0
    if len(left) < 2 or len(right) < 2:
        return 0.0

    def bigrams(text: str) -> list[str]:
        return [text[index:index + 2] for index in range(len(text) - 1)]

    a = bigrams(left)
    b = bigrams(right)
    remaining = list(b)
    matches = 0
    for item in a:
        if item in remaining:
            matches += 1
            remaining.remove(item)
    return (2.0 * matches) / (len(a) + len(b))


def jaccard(left: set[str], right: set[str]) -> float:
    """Return Jaccard similarity for two sets."""
    if not left and not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def is_valid_chunk(value: Any) -> bool:
    """Return whether a value can become a usable EvidenceChunk."""
    return (
        isinstance(value, EvidenceChunk)
        and isinstance(value.chunk_id, str)
        and bool(value.chunk_id.strip())
        and isinstance(value.text, str)
        and bool(value.text.strip())
    )


def build_idf(document_terms: Sequence[set[str]]) -> dict[str, float]:
    """Build positive inverse-document-frequency weights."""
    document_count = len(document_terms)
    if document_count == 0:
        return {}
    frequencies: dict[str, int] = {}
    for terms in document_terms:
        for term in terms:
            frequencies[term] = frequencies.get(term, 0) + 1
    return {
        term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in frequencies.items()
    }


def normalize_prior(values: Sequence[float]) -> list[float]:
    """Normalize finite prior scores to [0,1], returning all zero for ties."""
    finite = [safe_float(value) for value in values]
    low = min(finite)
    high = max(finite)
    if high <= low:
        return [0.0] * len(finite)
    return [(value - low) / (high - low) for value in finite]


def apply_prior(relevance: float, prior: float | None) -> float:
    """Apply a small prior bonus only to lexically relevant content."""
    relevance = safe_float(relevance)
    if relevance <= 0.0 or prior is None:
        return relevance
    normalized_prior = min(1.0, max(0.0, safe_float(prior)))
    bonus = 0.08 * normalized_prior * (0.25 + 0.75 * relevance)
    return min(1.0, relevance + bonus)


def combine_features(features: dict[str, float | None]) -> float:
    """Combine weighted applicable retrieval features."""
    weights = {
        "bm25": 0.45,
        "coverage": 0.30,
        "phrase": 0.15,
        "name": 0.10,
    }
    total = 0.0
    weight_total = 0.0
    for name, value in features.items():
        if value is None:
            continue
        weight = weights.get(name, 0.0)
        total += weight * min(1.0, max(0.0, safe_float(value)))
        weight_total += weight
    if weight_total <= 0.0:
        return 0.0
    return min(1.0, total / weight_total)


class RerankerAgent(BaseAgent):
    """Deduplicate and rank candidate evidence for the downstream grader."""

    name = "reranker"

    def __init__(
        self,
        top_k: int = 5,
        *,
        top_n: int | None = None,
        llm: RerankerLLM | None = None,
        scorer: SemanticScorer | None = None,
        min_score: float = 0.12,
        relative_cutoff: float = 0.25,
        duplicate_threshold: float = 0.92,
    ) -> None:
        """Create a reranker and validate all numeric configuration."""
        selected_top = top_n if top_n is not None else top_k
        if isinstance(selected_top, bool) or not isinstance(selected_top, int) or selected_top < 1:
            raise ValueError("top_k/top_n must be an integer of at least 1.")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
            raise ValueError("min_score must be numeric.")
        if not 0.0 <= float(min_score) <= 1.0:
            raise ValueError("min_score must be between 0 and 1.")
        if isinstance(relative_cutoff, bool) or not isinstance(relative_cutoff, (int, float)):
            raise ValueError("relative_cutoff must be numeric.")
        if not 0.0 <= float(relative_cutoff) <= 1.0:
            raise ValueError("relative_cutoff must be between 0 and 1.")
        if isinstance(duplicate_threshold, bool) or not isinstance(duplicate_threshold, (int, float)):
            raise ValueError("duplicate_threshold must be numeric.")
        if not 0.0 <= float(duplicate_threshold) <= 1.0:
            raise ValueError("duplicate_threshold must be between 0 and 1.")
        self.top_k = selected_top
        self.top_n = selected_top
        self._llm = llm
        self._scorer = scorer
        self.min_score = float(min_score)
        self.relative_cutoff = float(relative_cutoff)
        self.duplicate_threshold = float(duplicate_threshold)

    def run(self, state: AgentState) -> AgentResult:
        """Rank candidates without mutating the supplied state or chunks."""
        candidates = getattr(state, "candidates", None)
        if candidates is None:
            candidates = []
        if not isinstance(candidates, (list, tuple)):
            return AgentResult(
                agent_name=self.name,
                error="candidates must be a list or tuple.",
            )
        if not candidates:
            ranked_fallback = getattr(state, "ranked_evidence", None)
            if isinstance(ranked_fallback, (list, tuple)) and ranked_fallback:
                candidates = ranked_fallback

        if not candidates:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary="Insufficient candidates: No candidates to rerank",
            )

        valid: list[EvidenceChunk] = [item for item in candidates if is_valid_chunk(item)]
        skipped = len(candidates) - len(valid)
        if not valid:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary=f"Insufficient candidates: 0 usable of {len(candidates)}.",
            )

        deduplicated = self._deduplicate(valid)
        deduplicated = self._collapse_near_duplicates(deduplicated)
        if not deduplicated:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary="Insufficient candidates: 0 usable after deduplication.",
            )

        query = self._select_query(state)
        query_terms = content_tokens(query)
        if not query_terms:
            selected = sorted(
                deduplicated,
                key=lambda item: (
                    -safe_float(item.score),
                    item.chunk_id,
                ),
            )[:self.top_k]
            ranked = [
                replace(item, score=safe_float(item.score))
                for item in selected
            ]
            summary = (
                f"Reranked {len(deduplicated)} candidates to {len(ranked)} "
                "(retriever score only)"
            )
            if skipped:
                summary += f"; skipped {skipped}"
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": ranked},
                decision_summary=summary,
            )

        lexical_scores = self._lexical_scores(query_terms, deduplicated)
        priors = normalize_prior([safe_float(item.score) for item in deduplicated])
        lexical_scores = [
            apply_prior(score, prior)
            for score, prior in zip(lexical_scores, priors)
        ]

        semantic_scores: dict[str, float] | None = None
        semantic_kind = "lexical"
        if self._llm is not None:
            semantic_scores = self._score_with_llm(deduplicated, query)
            if semantic_scores is not None:
                semantic_kind = "llm+lexical"
        if semantic_scores is None and self._scorer is not None:
            semantic_scores = self._score_with_scorer(deduplicated, query)
            if semantic_scores is not None:
                semantic_kind = "lexical+scorer"

        ranked_pairs: list[tuple[EvidenceChunk, float]] = []
        for chunk, lexical in zip(deduplicated, lexical_scores):
            if semantic_scores is not None:
                final = 0.7 * semantic_scores.get(chunk.chunk_id, 0.0) + 0.3 * lexical
            else:
                final = lexical
            ranked_pairs.append((chunk, min(1.0, max(0.0, safe_float(final)))))

        ranked_pairs.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        positive = any(score > 0.0 for _, score in ranked_pairs)
        if positive:
            max_score = ranked_pairs[0][1]
            cutoff = max(self.min_score, max_score * self.relative_cutoff)
            ranked_pairs = [
                pair for pair in ranked_pairs
                if pair[1] >= cutoff and pair[1] > 0.0
            ]
        elif not (self._llm is not None or self._scorer is not None):
            ranked_pairs = []

        selected_pairs = ranked_pairs[:self.top_k]
        if not selected_pairs:
            return AgentResult(
                agent_name=self.name,
                output={"ranked_evidence": []},
                decision_summary=f"Insufficient candidates: skipped {skipped}" if skipped else "Insufficient candidates",
            )

        ranked = [replace(chunk, score=score) for chunk, score in selected_pairs]
        if semantic_scores is None:
            detail = "lexical only"
            if (self._llm is not None or self._scorer is not None):
                detail = "lexical only, LLM failed" if self._llm is not None else "lexical only"
        else:
            detail = semantic_kind
        summary = f"Reranked {len(deduplicated)} candidates to {len(ranked)} ({detail})"
        if skipped:
            summary += f"; skipped {skipped}"
        if not positive:
            summary += "; all lexical scores were zero"
        return AgentResult(
            agent_name=self.name,
            output={"ranked_evidence": ranked},
            decision_summary=summary,
        )

    def _select_query(self, state: AgentState) -> str:
        """Prefer resolved/subquestion queries, otherwise the raw question."""
        resolved = getattr(state, "resolved_question", None)
        if isinstance(resolved, str) and resolved.strip():
            return " ".join(resolved.split())
        subquestions = getattr(state, "subquestions", None)
        if isinstance(subquestions, (list, tuple)):
            parts = [
                item.strip()
                for item in subquestions
                if isinstance(item, str) and item.strip()
            ]
            if parts:
                return " ".join(parts)
        question = getattr(state, "question", "")
        return " ".join(question.split()) if isinstance(question, str) else ""

    @staticmethod
    def _deduplicate(chunks: Sequence[EvidenceChunk]) -> list[EvidenceChunk]:
        """Keep the highest-scored chunk for each chunk identifier."""
        best: dict[str, EvidenceChunk] = {}
        for chunk in chunks:
            prior = best.get(chunk.chunk_id)
            if prior is None or safe_float(chunk.score) > safe_float(prior.score):
                best[chunk.chunk_id] = chunk
        return list(best.values())

    def _collapse_near_duplicates(self, chunks: Sequence[EvidenceChunk]) -> list[EvidenceChunk]:
        """Collapse highly similar text while preserving distinct chunk identifiers."""
        collapsed: list[EvidenceChunk] = []
        for chunk in chunks:
            duplicate = False
            for existing in collapsed:
                similarity = jaccard(
                    set(content_tokens(chunk.text)),
                    set(content_tokens(existing.text)),
                )
                if similarity >= self.duplicate_threshold:
                    if (safe_float(chunk.score), chunk.doc_name) > (
                        safe_float(existing.score),
                        existing.doc_name,
                    ):
                        index = collapsed.index(existing)
                        collapsed[index] = chunk
                    duplicate = True
                    break
            if not duplicate:
                collapsed.append(chunk)
        return collapsed

    def _lexical_scores(
        self,
        query_terms: Sequence[str],
        chunks: Sequence[EvidenceChunk],
    ) -> list[float]:
        """Compute deterministic BM25-like, coverage, phrase, and name features."""
        term_sets = [set(content_tokens(chunk.text)) for chunk in chunks]
        idf = build_idf(term_sets)
        query_set = set(query_terms)
        query_text = " ".join(query_terms)
        scores: list[float] = []
        for chunk, terms in zip(chunks, term_sets):
            exact_matches = 0.0
            for term in query_terms:
                if term in terms:
                    exact_matches += 1.0
                    continue
                fuzzy = max(
                    (dice_similarity(term, candidate) for candidate in terms),
                    default=0.0,
                )
                if fuzzy >= 0.78:
                    exact_matches += 0.45 + 0.55 * fuzzy
            coverage = exact_matches / len(query_terms) if query_terms else 0.0

            bm25 = 0.0
            text_terms = content_tokens(chunk.text)
            length = len(text_terms)
            for term in query_set:
                frequency = text_terms.count(term)
                if frequency:
                    bm25 += idf.get(term, 1.0) * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * length / 120.0))
            bm25 = min(1.0, bm25 / max(1.0, len(query_set) * 1.4))

            normalized_text = " ".join(content_tokens(chunk.text))
            phrase = 1.0 if len(query_terms) >= 2 and query_text in normalized_text else 0.0
            name_terms = set(content_tokens(chunk.doc_name))
            name = jaccard(query_set, name_terms)
            combined = combine_features({
                "bm25": bm25,
                "coverage": coverage,
                "phrase": phrase,
                "name": name,
            })
            scores.append(combined)
        return scores

    def _score_with_scorer(
        self,
        chunks: Sequence[EvidenceChunk],
        question: str,
    ) -> dict[str, float] | None:
        """Call an optional scorer once and validate its complete result."""
        try:
            values = self._scorer.score(question, [chunk.text for chunk in chunks])  # type: ignore[union-attr]
            if not isinstance(values, (list, tuple)) or len(values) != len(chunks):
                return None
            return {
                chunk.chunk_id: min(1.0, max(0.0, safe_float(value)))
                for chunk, value in zip(chunks, values)
            }
        except Exception:
            return None

    def _score_with_llm(
        self,
        chunks: Sequence[EvidenceChunk],
        question: str,
    ) -> dict[str, float] | None:
        """Ask Gemini-compatible JSON generation for candidate scores in one call."""
        prompt = (
            "Score each evidence chunk for relevance to the question.\n"
            "Return ONLY a JSON object with one key: \"scores\".\n"
            "\"scores\" is an object mapping each chunk ID to a number between 0 and 1.\n"
            "Use the chunk IDs exactly as supplied. Do not add other keys.\n\n"
            f"QUESTION:\n{question}\n\nCANDIDATES:\n"
            + "\n".join(
                f"[chunk_id: {chunk.chunk_id}]\n{chunk.text}"
                for chunk in chunks
            )
        )
        try:
            result = self._llm.generate_json(  # type: ignore[union-attr]
                prompt,
                system_instruction="Score evidence relevance and return only the requested JSON object.",
            )
            require_keys(result, ("scores",))
            scores = result["scores"]
            if not isinstance(scores, dict):
                raise ValidationError("scores must be a JSON object.")
            output: dict[str, float] = {}
            known_ids = {chunk.chunk_id for chunk in chunks}
            for chunk_id, value in scores.items():
                if chunk_id in known_ids:
                    numeric = safe_float(value)
                    output[str(chunk_id)] = min(1.0, max(0.0, numeric))
            return output if output else None
        except Exception:
            return None
