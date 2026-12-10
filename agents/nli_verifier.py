"""Semantic support checking for the Verifier using the fine-tuned DiCo-NLI model.

The model is a ModernBERT-base checkpoint fine-tuned on SemEval-2027 Task 2
Track 1 (see the ``semeval-2027-dico-nli/`` project in this repository). The
Verifier pairs every answer claim with the evidence chunks that could support
it, treats the evidence as the premise and the claim as the hypothesis, and maps
the four-way directional prediction to a support verdict:

- ``EQUIVALENCE`` / ``FORWARD_ENTAILMENT``: the evidence entails the claim.
- ``BACKWARD_ENTAILMENT``: only the claim entails the evidence, so the claim
  states more than the evidence supports.
- ``NEGATIVE_OTHER``: the evidence does not support the claim.

``torch`` and ``transformers`` are imported lazily so imports, unit tests and
the rest of the application keep working when the optional model is not installed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from core.errors import AgentError
from core.state import EvidenceChunk

SUPPORTED_LABELS = frozenset({"EQUIVALENCE", "FORWARD_ENTAILMENT"})
OVERCLAIM_LABELS = frozenset({"BACKWARD_ENTAILMENT"})
UNSUPPORTED_LABELS = frozenset({"NEGATIVE_OTHER"})

DEFAULT_CONFIDENCE_THRESHOLD = 0.55
DEFAULT_MAX_LENGTH = 96
DEFAULT_BATCH_SIZE = 16
MAX_CLAIMS = 12
MAX_CHUNKS_PER_CLAIM = 4
MAX_UNITS_PER_CLAIM = 3
MIN_CLAIM_CHARS = 4

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+")
_DOT_MASK = "\u0001"
_ABBREVIATIONS = (
    "p.m.", "a.m.", "e.g.", "i.e.", "etc.", "vs.", "no.", "u.s.", "ph.d.",
    "dr.", "mr.", "ms.", "mrs.", "prof.", "approx.", "fig.", "vol.",
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while protecting common abbreviations."""
    masked = text
    for abbreviation in _ABBREVIATIONS:
        masked = re.sub(
            re.escape(abbreviation),
            lambda match: match.group(0).replace(".", _DOT_MASK),
            masked,
            flags=re.IGNORECASE,
        )
    sentences: list[str] = []
    for piece in _SENTENCE_BOUNDARY.split(masked):
        cleaned = " ".join(piece.replace(_DOT_MASK, ".").split())
        if cleaned:
            sentences.append(cleaned)
    return sentences


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-like claims that can be checked individually."""
    return [claim for claim in split_sentences(answer) if len(claim) >= MIN_CLAIM_CHARS][:MAX_CLAIMS]


def _content_tokens(text: str) -> set[str]:
    """Tokenize text into lowercased content tokens for overlap scoring."""
    return {token for token in _WORD.findall(text.casefold()) if len(token) > 2}


def _shorten(text: str, limit: int = 70) -> str:
    """Shorten text for a decision summary without cutting mid-word."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _normalize_id2label(raw: Any) -> dict[int, str]:
    """Coerce a model's id-to-label mapping into integer keys."""
    if not isinstance(raw, dict):
        return {}
    normalized: dict[int, str] = {}
    for key, value in raw.items():
        try:
            normalized[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return normalized


@dataclass(frozen=True)
class ClaimCheck:
    """One claim-to-evidence NLI decision."""

    claim: str
    chunk_id: str
    label: str
    confidence: float
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the check."""
        return {
            "claim": self.claim,
            "chunk_id": self.chunk_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "unit": _shorten(self.unit, 110),
        }


@dataclass
class NliSupportReport:
    """Aggregate semantic support report for one answer."""

    status: str
    reason: str
    checks: list[ClaimCheck] = field(default_factory=list)
    supported_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    uncertain_claims: list[str] = field(default_factory=list)
    model_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the report."""
        return {
            "status": self.status,
            "reason": self.reason,
            "model": self.model_name,
            "checked_pairs": len(self.checks),
            "supported_claims": self.supported_claims,
            "unsupported_claims": self.unsupported_claims,
            "uncertain_claims": self.uncertain_claims,
            "checks": [check.to_dict() for check in self.checks],
        }


@runtime_checkable
class NLISupportProtocol(Protocol):
    """Describe the semantic support checker used by the Verifier."""

    def check_claims(
        self,
        answer: str,
        evidence: Sequence[EvidenceChunk],
        citations: Sequence[str] = (),
    ) -> NliSupportReport: ...


class ModernBertNLISupport:
    """Check answer claims against evidence with the fine-tuned support model."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str | None = None,
    ) -> None:
        """Store the model location and checking parameters without loading the model."""
        if not isinstance(model_name_or_path, str) or not model_name_or_path.strip():
            raise ValueError("model_name_or_path must be a non-empty string.")
        if not 0.0 <= float(confidence_threshold) <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be positive integers.")
        self.model_name = model_name_or_path.strip()
        self.confidence_threshold = float(confidence_threshold)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._requested_device = device
        self._runtime: tuple[Any, Any, Any, str, dict[int, str]] | None = None

    def _ensure_runtime(self) -> tuple[Any, Any, Any, str, dict[int, str]]:
        """Load the tokenizer and model on first use, or raise an AgentError."""
        if self._runtime is not None:
            return self._runtime
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise AgentError("Install torch and transformers to use the NLI verifier.") from error
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        except Exception as error:
            raise AgentError(f"Could not load the NLI support model '{self.model_name}': {error}") from error
        model.eval()
        device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        self._runtime = (tokenizer, model, torch, device, _normalize_id2label(model.config.id2label))
        return self._runtime

    def classify_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        """Classify (premise, hypothesis) pairs into the four directional labels."""
        if not pairs:
            return []
        tokenizer, model, torch, device, id2label = self._ensure_runtime()
        results: list[dict[str, Any]] = []
        with torch.inference_mode():
            for index in range(0, len(pairs), self.batch_size):
                batch = list(pairs[index : index + self.batch_size])
                encoded = tokenizer(
                    [premise for premise, _ in batch],
                    [hypothesis for _, hypothesis in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                probabilities = model(**encoded).logits.softmax(dim=-1).tolist()
                for row in probabilities:
                    best = max(range(len(row)), key=row.__getitem__)
                    label = id2label.get(best, str(best))
                    results.append(
                        {
                            "label": label,
                            "confidence": float(row[best]),
                            "probabilities": {
                                id2label.get(position, str(position)): float(probability)
                                for position, probability in enumerate(row)
                            },
                        }
                    )
        return results

    def check_claims(
        self,
        answer: str,
        evidence: Sequence[EvidenceChunk],
        citations: Sequence[str] = (),
    ) -> NliSupportReport:
        """Check every claim of an answer against the cited (or ranked) evidence."""
        claims = split_claims(answer)
        if not claims:
            return NliSupportReport(
                status="pass",
                reason="Semantic check skipped: no checkable claims were found.",
                model_name=self.model_name,
            )
        if not evidence:
            return NliSupportReport(
                status="retrieve_more",
                reason="Semantic check: no evidence is available to support the answer.",
                model_name=self.model_name,
            )

        candidates = self._candidate_chunks(evidence, citations)
        pairing = [
            (claim, chunk_id, unit_text)
            for claim in claims
            for unit_text, chunk_id in self._candidate_units(claim, candidates)
        ]
        predictions = self.classify_pairs([(unit_text, claim) for claim, _, unit_text in pairing])
        checks = [
            ClaimCheck(
                claim=claim,
                chunk_id=chunk_id,
                unit=unit_text,
                label=prediction["label"],
                confidence=prediction["confidence"],
            )
            for (claim, chunk_id, unit_text), prediction in zip(pairing, predictions)
        ]

        best: dict[str, ClaimCheck] = {}
        for check in checks:
            current = best.get(check.claim)
            if current is None or check.confidence > current.confidence:
                best[check.claim] = check

        supported: list[str] = []
        unsupported: list[str] = []
        uncertain: list[str] = []
        for claim in claims:
            decision = best.get(claim)
            if decision is None or decision.confidence < self.confidence_threshold:
                uncertain.append(claim)
            elif decision.label in SUPPORTED_LABELS:
                supported.append(claim)
            else:
                unsupported.append(claim)

        if unsupported:
            example = best[unsupported[0]]
            reason = (
                f"Semantic check: {len(unsupported)} of {len(claims)} claim(s) are not supported by the evidence "
                f'(e.g. "{_shorten(unsupported[0])}" vs {example.chunk_id}: {example.label}).'
            )
            return NliSupportReport(
                status="revise",
                reason=reason,
                checks=checks,
                supported_claims=supported,
                unsupported_claims=unsupported,
                uncertain_claims=uncertain,
                model_name=self.model_name,
            )
        if uncertain:
            reason = (
                f"Semantic check: {len(supported)} of {len(claims)} claim(s) are supported; "
                f"{len(uncertain)} are below the {self.confidence_threshold:g} confidence threshold."
            )
        else:
            reason = f"Semantic check: all {len(claims)} claim(s) are entailed by the evidence."
        return NliSupportReport(
            status="pass",
            reason=reason,
            checks=checks,
            supported_claims=supported,
            unsupported_claims=unsupported,
            uncertain_claims=uncertain,
            model_name=self.model_name,
        )

    @staticmethod
    def _candidate_chunks(evidence: Sequence[EvidenceChunk], citations: Sequence[str]) -> list[EvidenceChunk]:
        """Prefer the cited chunks, falling back to the highest-ranked evidence."""
        if citations:
            cited_ids = set(citations)
            cited = [chunk for chunk in evidence if chunk.chunk_id in cited_ids]
            if cited:
                return cited[:MAX_CHUNKS_PER_CLAIM]
        return list(evidence[:MAX_CHUNKS_PER_CLAIM])

    def _candidate_units(self, claim: str, chunks: Sequence[EvidenceChunk]) -> list[tuple[str, str]]:
        """Rank evidence sentences for one claim and return (unit_text, chunk_id) pairs.

        The support model was fine-tuned on sentence-level pairs, so whole
        chunks are split into sentences and the best-matching sentences are
        checked against the claim.
        """
        claim_tokens = _content_tokens(claim)
        scored: list[tuple[int, str, str]] = []
        for chunk in chunks:
            for sentence in split_sentences(chunk.text):
                overlap = len(claim_tokens & _content_tokens(sentence))
                if overlap:
                    scored.append((overlap, sentence, chunk.chunk_id))
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            return [(sentence, chunk_id) for _, sentence, chunk_id in scored[:MAX_UNITS_PER_CLAIM]]
        fallback = chunks[0] if chunks else None
        if fallback is None:
            return []
        return [(sentence, fallback.chunk_id) for sentence in split_sentences(fallback.text)[:MAX_UNITS_PER_CLAIM]] or [
            (fallback.text, fallback.chunk_id)
        ]
