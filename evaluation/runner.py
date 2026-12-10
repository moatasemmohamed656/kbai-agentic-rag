"""Load the evaluation corpus, run all modes, and persist comparison results."""

import json
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

from agents.retriever import SearchBackend
from app.llm_factory import make_llm_client
from config.settings import Settings
from core.errors import LLMError
from evaluation.metrics import answer_correctness, faithfulness
from evaluation.modes import agentic_rag, direct_llm, traditional_rag
from llm.client import GeminiClientProtocol


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "datasets" / "questions.json"
DOCUMENTS_PATH = ROOT / "data" / "documents"
EVALUATION_STORAGE = ROOT / "data" / "eval" / "knowledge_base"
RESULTS_PATH = ROOT / "data" / "eval" / "results.json"
MODES = ("direct_llm", "traditional_rag", "agentic_rag")


class RateLimitReachedError(RuntimeError):
    """Stop an evaluation run after a rate-limited LLM call."""


class _DelayedLLM:
    """Forward LLM calls while applying the configured inter-call delay."""

    def __init__(self, client: GeminiClientProtocol, delay_seconds: float) -> None:
        self._client = client
        self._delay_seconds = delay_seconds
        self._call_count = 0
        self.rate_limit_reached = False

    @property
    def token_usage(self) -> dict[str, int] | None:
        """Forward SDK token usage."""
        return getattr(self._client, "token_usage", None)

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str:
        """Forward one text call with delay and rate-limit tracking."""
        return self._call("generate_text", prompt, system_instruction)

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
        """Forward one JSON call with delay and rate-limit tracking."""
        return self._call("generate_json", prompt, system_instruction)

    def complete(self, prompt: str) -> str:
        """Forward one completion call with delay and rate-limit tracking."""
        return self._call("complete", prompt)

    def _call(self, method_name: str, *args: Any) -> Any:
        """Execute an LLM method, sleeping before calls after the first."""
        if self._call_count > 0 and self._delay_seconds > 0:
            sleep(self._delay_seconds)
        self._call_count += 1
        try:
            method = getattr(self._client, method_name)
            return method(*args)
        except Exception as error:
            if _is_rate_limit_error(error):
                self.rate_limit_reached = True
            raise


def run_comparison(
    settings: Settings,
    *,
    llm: GeminiClientProtocol | None = None,
    knowledge_base: SearchBackend | None = None,
    questions: list[dict[str, Any]] | None = None,
    results_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run each question in all three modes and save the results as JSON."""
    client = llm if llm is not None else make_llm_client(settings)
    if client is None:
        raise LLMError("Set GEMINI_API_KEY to run the evaluation comparison.")
    question_set = questions if questions is not None else _load_questions()
    if not question_set:
        raise ValueError("The evaluation question dataset is empty.")
    if settings.EVAL_MAX_QUESTIONS > 0:
        question_set = question_set[:settings.EVAL_MAX_QUESTIONS]
    index = knowledge_base if knowledge_base is not None else _load_evaluation_index(settings)

    destination = results_path if results_path is not None else RESULTS_PATH
    saved_results = _load_saved_results(destination)
    completed_pairs = {
        (str(result.get("mode")), str(result.get("question_id")))
        for result in saved_results
    }
    delayed_client = _DelayedLLM(client, float(settings.EVAL_DELAY_SECONDS))

    runners = {
        "direct_llm": lambda item: direct_llm.run(item, settings, delayed_client),
        "traditional_rag": lambda item: traditional_rag.run(item, settings, delayed_client, index),
        "agentic_rag": lambda item: agentic_rag.run(item, settings, delayed_client, index),
    }
    for question in question_set:
        _validate_question(question)
        expected = str(question.get("expected_answer", ""))
        for mode_name in MODES:
            pair = (mode_name, str(question["id"]))
            if pair in completed_pairs:
                continue
            before_usage = _token_counts(delayed_client)
            started = perf_counter()
            try:
                mode_result = runners[mode_name](question)
                if delayed_client.rate_limit_reached:
                    raise RateLimitReachedError(
                        f"Rate limit reached. Saved {len(saved_results)} results. "
                        "Run again later to continue."
                    )
                latency_ms = (perf_counter() - started) * 1000
                correctness = answer_correctness(
                    delayed_client,
                    str(question["question"]),
                    expected,
                    mode_result.actual,
                    str(question["category"]),
                )
                if delayed_client.rate_limit_reached:
                    raise RateLimitReachedError(
                        f"Rate limit reached. Saved {len(saved_results)} results. "
                        "Run again later to continue."
                    )
            except Exception as error:
                if _is_rate_limit_error(error) or delayed_client.rate_limit_reached:
                    raise RateLimitReachedError(
                        f"Rate limit reached. Saved {len(saved_results)} results. "
                        "Run again later to continue."
                    ) from None
                raise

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
                "latency_ms": round(latency_ms, 3),
                "agent_calls": mode_result.agent_calls,
                "retrieval_rounds": mode_result.retrieval_rounds,
                "token_usage": _usage_delta(before_usage, _token_counts(delayed_client)),
            }
            result = {
                "mode": mode_name,
                "question_id": question["id"],
                "question": question["question"],
                "expected": expected,
                "actual": mode_result.actual,
                "passed": correctness["score"] == 1,
                "metrics": metrics,
            }
            saved_results = _replace_saved_pair(saved_results, result)
            completed_pairs.add(pair)
            _save_results(destination, saved_results)

    return saved_results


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


def _is_rate_limit_error(error: BaseException) -> bool:
    """Return whether an exception describes HTTP 429 or Gemini quota exhaustion."""
    message = str(error).upper()
    return "429" in message or "RESOURCE_EXHAUSTED" in message


def _load_saved_results(destination: Path) -> list[dict[str, Any]]:
    """Load and validate saved comparison results, using an empty list when absent."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        return []
    try:
        payload = json.loads(destination.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _replace_saved_pair(
    saved_results: list[dict[str, Any]],
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replace an existing (mode, question_id) record or append it."""
    pair = (str(result.get("mode")), str(result.get("question_id")))
    replaced: list[dict[str, Any]] = []
    replaced_existing = False
    for saved in saved_results:
        saved_pair = (
            str(saved.get("mode")),
            str(saved.get("question_id")),
        )
        if saved_pair == pair:
            if not replaced_existing:
                replaced.append(result)
                replaced_existing = True
            continue
        replaced.append(saved)
    if not replaced_existing:
        replaced.append(result)
    return replaced


def _save_results(destination: Path, results: list[dict[str, Any]]) -> None:
    """Write the complete result list immediately after a pair completes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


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
