"""Load the evaluation corpus, run all modes, and persist comparison results."""

import json
from pathlib import Path
from time import perf_counter
from typing import Any

from agents.nli_verifier import ModernBertNLISupport
from agents.retriever import SearchBackend
from app.llm_factory import make_llm_client
from config.settings import Settings
from core.errors import LLMError
from evaluation.metrics import answer_correctness, faithfulness, semantic_faithfulness
from evaluation.modes import agentic_rag, direct_llm, traditional_rag
from llm.client import GeminiClientProtocol


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "datasets" / "questions.json"
DOCUMENTS_PATH = ROOT / "data" / "documents"
EVALUATION_STORAGE = ROOT / "data" / "eval" / "knowledge_base"
RESULTS_PATH = ROOT / "data" / "eval" / "results.json"
MODES = ("direct_llm", "traditional_rag", "agentic_rag")


def run_comparison(
    settings: Settings,
    *,
    llm: GeminiClientProtocol | None = None,
    knowledge_base: SearchBackend | None = None,
    questions: list[dict[str, Any]] | None = None,
    results_path: Path | None = None,
    nli_support: Any | None = None,
) -> list[dict[str, Any]]:
    """Run each question in all three modes and save the results as JSON."""
    client = llm if llm is not None else make_llm_client(settings)
    if client is None:
        raise LLMError("Set GEMINI_API_KEY to run the evaluation comparison.")
    question_set = questions if questions is not None else _load_questions()
    if not question_set:
        raise ValueError("The evaluation question dataset is empty.")
    index = knowledge_base if knowledge_base is not None else _load_evaluation_index(settings)
    semantic_support = nli_support
    if semantic_support is None and settings.nli_verifier_enabled:
        semantic_support = ModernBertNLISupport(
            settings.nli_model_name,
            confidence_threshold=settings.nli_confidence_threshold,
        )

    runners = {
        "direct_llm": lambda item: direct_llm.run(item, settings, client),
        "traditional_rag": lambda item: traditional_rag.run(item, settings, client, index),
        "agentic_rag": lambda item: agentic_rag.run(item, settings, client, index),
    }
    results: list[dict[str, Any]] = []
    for question in question_set:
        _validate_question(question)
        expected = str(question.get("expected_answer", ""))
        for mode_name in MODES:
            before_usage = _token_counts(client)
            started = perf_counter()
            mode_result = runners[mode_name](question)
            latency_ms = (perf_counter() - started) * 1000
            correctness = answer_correctness(
                client,
                str(question["question"]),
                expected,
                mode_result.actual,
                str(question["category"]),
            )
            metrics: dict[str, Any] = {
                "answer_correctness": correctness,
                "faithfulness": (
                    "N/A"
                    if mode_name == "direct_llm"
                    else faithfulness(
                        mode_result.citations,
                        {chunk.chunk_id for chunk in mode_result.evidence},
                    )
                ),
                "semantic_faithfulness": _semantic_metric(semantic_support, mode_name, mode_result),
                "latency_ms": round(latency_ms, 3),
                "agent_calls": mode_result.agent_calls,
                "retrieval_rounds": mode_result.retrieval_rounds,
                "token_usage": _usage_delta(before_usage, _token_counts(client)),
            }
            results.append({
                "mode": mode_name,
                "question_id": question["id"],
                "question": question["question"],
                "expected": expected,
                "actual": mode_result.actual,
                "passed": correctness["score"] == 1,
                "metrics": metrics,
            })

    destination = results_path if results_path is not None else RESULTS_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def _load_questions() -> list[dict[str, Any]]:
    """Read and validate the on-disk question dataset."""
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("The evaluation dataset must be a JSON array of question objects.")
    return payload


def _validate_question(question: dict[str, Any]) -> None:
    """Check the minimum fields required for a comparison case."""
    required = ("id", "question", "category")
    missing = [key for key in required if not question.get(key)]
    if missing:
        raise ValueError(f"Evaluation question is missing required fields: {', '.join(missing)}.")
    if not isinstance(question.get("history", []), list):
        raise ValueError(f"Evaluation question {question['id']} has invalid history.")


def _load_evaluation_index(settings: Settings) -> SearchBackend:
    """Synchronize the fictional policy corpus into its dedicated persistent index."""
    from app.services import KnowledgeBaseService

    sources = sorted(DOCUMENTS_PATH.glob("*.txt"))
    if not sources:
        raise FileNotFoundError(f"No TXT evaluation documents found in {DOCUMENTS_PATH}.")
    index = KnowledgeBaseService(settings=settings, storage_dir=EVALUATION_STORAGE)
    expected_names = {path.name for path in sources}
    existing = {str(item["name"]): item for item in index.list_documents()}

    for old_name in existing.keys() - expected_names:
        index.remove_document(old_name)
    for source in sources:
        recorded = existing.get(source.name)
        if recorded is not None and recorded.get("size_bytes") == source.stat().st_size:
            continue
        if recorded is not None:
            index.remove_document(source.name)
        index.add_document(source.name, source.read_bytes())
    return index


def _token_counts(client: Any) -> dict[str, int] | None:
    """Read accumulated token counts when the Gemini SDK exposes them."""
    usage = getattr(client, "token_usage", None)
    if not isinstance(usage, dict):
        return None
    return {
        str(key): value
        for key, value in usage.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }


def _usage_delta(
    before: dict[str, int] | None,
    after: dict[str, int] | None,
) -> dict[str, int] | str:
    """Return per-question token deltas or the documented unavailable marker."""
    if after is None:
        return "N/A"
    previous = before or {}
    delta = {key: value - previous.get(key, 0) for key, value in after.items()}
    return delta if delta else "N/A"


def _semantic_metric(nli_support: Any | None, mode_name: str, mode_result: Any) -> dict[str, Any] | str:
    """Compute the optional claim-level entailment metric, or report it unavailable."""
    if mode_name == "direct_llm" or nli_support is None:
        return "N/A"
    try:
        return semantic_faithfulness(nli_support, mode_result.actual, mode_result.evidence)
    except Exception as error:
        return {"score": "N/A", "reason": f"NLI support model unavailable: {error}"}
