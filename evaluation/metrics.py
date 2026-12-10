"""Calculate answer correctness, citation faithfulness, and execution metrics."""

from collections.abc import Sequence
from typing import Any, Protocol


class JsonJudge(Protocol):
    """Describe the JSON-generation interface used for answer judging."""

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]: ...


CORRECTNESS_RUBRIC = (
    "Score 1 only when the actual answer conveys the key facts in the reference answer "
    "without contradicting them. Accept concise paraphrases and equivalent date or number "
    "formats. Score 0 when a required fact is missing, materially wrong, or unsupported. "
    "For an unanswerable question, an explicit abstention is correct; an invented answer is not."
)


def is_abstention(answer: str) -> bool:
    """Return whether an answer explicitly declines or lacks enough information."""
    normalized = " ".join(answer.casefold().split())
    if not normalized:
        return True
    markers = (
        "do not contain enough information",
        "does not contain enough information",
        "not enough information",
        "not stated in the documents",
        "not provided in the documents",
        "not specified in the documents",
        "documents do not state",
        "documents do not provide",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "i don't know",
        "i do not know",
        "no information about",
        "not available in the documents",
    )
    return any(marker in normalized for marker in markers)


def answer_correctness(
    llm: JsonJudge,
    question: str,
    expected_answer: str,
    actual_answer: str,
    category: str,
) -> dict[str, Any]:
    """LLM-judge an answer against its reference, with deterministic abstention handling."""
    if category == "unanswerable" and is_abstention(actual_answer):
        return {"score": 1, "reason": "Correctly abstained on an unanswerable question."}

    prompt = f"""Judge the answer against the reference using this rubric:
{CORRECTNESS_RUBRIC}

Return ONLY a JSON object with "score" (integer 0 or 1) and "reason" (brief explanation).
Question category: {category}
Question: {question}
Reference answer: {expected_answer}
Actual answer: {actual_answer}
"""
    result = llm.generate_json(
        prompt,
        system_instruction="Evaluate answer correctness against the provided reference and rubric.",
    )
    score = result.get("score")
    reason = result.get("reason")
    if isinstance(score, bool) or score not in (0, 1):
        raise ValueError("Correctness judge must return score 0 or 1.")
    if not isinstance(reason, str):
        raise ValueError("Correctness judge must return a string reason.")
    return {"score": score, "reason": reason}


def faithfulness(citations: list[str], retrieved_chunk_ids: set[str]) -> dict[str, Any]:
    """Check that every citation refers to a chunk supplied as retrieved evidence."""
    invalid = list(dict.fromkeys(item for item in citations if item not in retrieved_chunk_ids))
    if invalid:
        return {
            "score": 0,
            "reason": f"Citation IDs absent from retrieved evidence: {', '.join(invalid)}.",
        }
    return {"score": 1, "reason": "Every citation ID exists in retrieved evidence."}


def semantic_faithfulness(nli_support: Any, answer: str, evidence: Sequence[Any]) -> dict[str, Any]:
    """Check that the evidence actually entails every claim of the answer.

    This complements ``faithfulness``: the citation check verifies that cited IDs
    exist in the retrieved set, while this check uses the fine-tuned directional
    NLI model to verify that the evidence supports what the answer says.
    """
    if not answer.strip():
        return {"score": 0, "reason": "The answer is empty."}
    report = nli_support.check_claims(answer, evidence)
    if not report.checks:
        return {"score": "N/A", "reason": report.reason}
    return {
        "score": 1 if report.status == "pass" else 0,
        "reason": report.reason,
        "semantic_check": report.to_dict(),
    }
