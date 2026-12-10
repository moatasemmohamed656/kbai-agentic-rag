"""Offline tests for evaluation metrics and the three-mode comparison runner."""

import json
from pathlib import Path
from typing import Any
import pytest

from config.settings import Settings
from core.state import EvidenceChunk
from evaluation.metrics import answer_correctness, faithfulness
from evaluation.runner import (
    MODES,
    RateLimitReachedError,
    _load_evaluation_index,
    run_comparison,
)


class FakeGemini:
    """Return mode-appropriate scripted results without network access."""

    token_usage: dict[str, int] | None = None

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str:
        del prompt, system_instruction
        return "The minimum cumulative GPA threshold is 2.00."

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
        del system_instruction
        if "Choose the best handling route" in prompt:
            return {
                "route": "general",
                "decision_summary": "General policy explanation.",
                "clarification_question": "",
            }
        if "Verify whether the answer" in prompt:
            return {"status": "pass", "reason": "The answer is consistent."}
        if "using ONLY the supplied document evidence" in prompt:
            return {
                "answer": "The minimum cumulative GPA threshold is 2.00.",
                "citations": ["chunk-1"],
            }
        if "Judge the answer against the reference" in prompt:
            return {"score": 1, "reason": "The answer states the required threshold."}
        raise AssertionError(f"Unexpected JSON-generation prompt: {prompt}")

    def complete(self, prompt: str) -> str:
        del prompt
        return '{"subquestions": []}'


class FakeKnowledgeBase:
    """Return a known policy chunk for traditional and agentic retrieval."""

    def document_names(self) -> list[str]:
        """Return the document name exposed to the Router."""
        return ["academic_probation.txt", "graduation_requirements.txt"]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        fusion_method: str = "weighted",
    ) -> list[EvidenceChunk]:
        del query, top_k, mode, alpha, fusion_method
        return [
            EvidenceChunk(
                chunk_id="chunk-1",
                doc_id="doc-1",
                doc_name="academic_probation.txt",
                page=None,
                text="A cumulative GPA below 2.00 triggers academic warning.",
                score=0.9,
            )
        ]


def test_answer_correctness_judges_against_reference() -> None:
    """Use a JSON judge and retain its score and brief reason."""
    fake = FakeGemini()
    result = answer_correctness(
        fake,
        "What GPA triggers academic warning?",
        "A GPA below 2.00 triggers academic warning.",
        "The minimum cumulative GPA threshold is 2.00.",
        "answerable",
    )
    assert result == {
        "score": 1,
        "reason": "The answer states the required threshold.",
    }


def test_unanswerable_abstention_is_correct_without_judging() -> None:
    """Count a clear abstention as correct without making a judge request."""
    class NoCallJudge:
        def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
            raise AssertionError("An explicit unanswerable abstention does not need judging.")

    result = answer_correctness(
        NoCallJudge(),
        "How do I renew a parking permit?",
        "The policy set does not say.",
        "I don't know; that information is not stated in the documents.",
        "unanswerable",
    )
    assert result["score"] == 1


def test_faithfulness_rejects_unknown_citation_ids() -> None:
    """Flag citations that do not refer to retrieved evidence."""
    result = faithfulness(["chunk-1", "missing"], {"chunk-1"})
    assert result["score"] == 0
    assert "missing" in result["reason"]


def test_runner_respects_max_questions(tmp_path: Path) -> None:
    """Run only the first requested number of questions in every mode."""
    questions = [
        {
            "id": "subset-1",
            "question": "What GPA triggers academic warning?",
            "category": "answerable",
            "history": [],
            "expected_answer": "A GPA below 2.00 triggers academic warning.",
            "expected_docs": ["academic_probation.txt"],
        },
        {
            "id": "subset-2",
            "question": "How many credits must be completed in residence?",
            "category": "answerable",
            "history": [],
            "expected_answer": "At least 30 credits.",
            "expected_docs": ["graduation_requirements.txt"],
        },
    ]
    results = run_comparison(
        Settings(EVAL_MAX_QUESTIONS=1, EVAL_DELAY_SECONDS=0),
        llm=FakeGemini(),
        knowledge_base=FakeKnowledgeBase(),
        questions=questions,
        results_path=tmp_path / "results.json",
    )

    assert len(results) == len(MODES)
    assert {item["question_id"] for item in results} == {"subset-1"}


def test_second_runner_run_skips_completed_pairs(tmp_path: Path) -> None:
    """Skip saved mode/question pairs instead of calling the LLM again."""
    class CountingGemini(FakeGemini):
        def __init__(self) -> None:
            self.calls = 0

        def generate_text(self, prompt: str, system_instruction: str | None = None) -> str:
            self.calls += 1
            return super().generate_text(prompt, system_instruction)

        def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
            self.calls += 1
            return super().generate_json(prompt, system_instruction)

        def complete(self, prompt: str) -> str:
            self.calls += 1
            return super().complete(prompt)

    questions = [
        {
            "id": "resume-1",
            "question": "What GPA triggers academic warning?",
            "category": "answerable",
            "history": [],
            "expected_answer": "A GPA below 2.00 triggers academic warning.",
            "expected_docs": ["academic_probation.txt"],
        },
    ]
    output_path = tmp_path / "results.json"
    first = CountingGemini()
    first_results = run_comparison(
        Settings(EVAL_MAX_QUESTIONS=1, EVAL_DELAY_SECONDS=0),
        llm=first,
        knowledge_base=FakeKnowledgeBase(),
        questions=questions,
        results_path=output_path,
    )
    assert len(first_results) == len(MODES)
    assert first.calls > 0

    second = CountingGemini()
    second_results = run_comparison(
        Settings(EVAL_MAX_QUESTIONS=1, EVAL_DELAY_SECONDS=0),
        llm=second,
        knowledge_base=FakeKnowledgeBase(),
        questions=questions,
        results_path=output_path,
    )
    assert len(second_results) == len(MODES)
    assert second.calls == 0


def test_rate_limit_stops_run_and_keeps_saved_results(tmp_path: Path) -> None:
    """Persist prior pairs and stop with the requested user-facing message."""
    class RateLimitGemini(FakeGemini):
        def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    question = {
        "id": "resume-limit",
        "question": "What GPA triggers academic warning?",
        "category": "answerable",
        "history": [],
        "expected_answer": "A GPA below 2.00 triggers academic warning.",
        "expected_docs": ["academic_probation.txt"],
    }
    output_path = tmp_path / "results.json"
    saved_pair = {
        "mode": "direct_llm",
        "question_id": "resume-limit",
        "question": question["question"],
        "expected": question["expected_answer"],
        "actual": "Saved answer.",
        "passed": True,
        "metrics": {},
    }
    output_path.write_text(json.dumps([saved_pair]), encoding="utf-8")

    with pytest.raises(
        RateLimitReachedError,
        match=r"^Rate limit reached\. Saved 1 results\. Run again later to continue\.$",
    ):
        run_comparison(
            Settings(EVAL_MAX_QUESTIONS=1, EVAL_DELAY_SECONDS=0),
            llm=RateLimitGemini(),
            knowledge_base=FakeKnowledgeBase(),
            questions=[question],
            results_path=output_path,
        )

    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    assert persisted == [saved_pair]


def test_runner_returns_and_persists_each_mode_question_pair(tmp_path: Path) -> None:
    """Run all three modes with fakes and persist one record per pair."""
    questions = [
        {
            "id": "test-q1",
            "question": "What GPA triggers academic warning?",
            "category": "answerable",
            "history": [],
            "expected_answer": "A GPA below 2.00 triggers academic warning.",
            "expected_docs": ["academic_probation.txt"],
        },
        {
            "id": "test-q2",
            "question": "How many credits must be completed in residence?",
            "category": "answerable",
            "history": [],
            "expected_answer": "At least 30 credits.",
            "expected_docs": ["graduation_requirements.txt"],
        },
    ]
    output_path = tmp_path / "results.json"
    results = run_comparison(
        Settings(EVAL_DELAY_SECONDS=0),
        llm=FakeGemini(),
        knowledge_base=FakeKnowledgeBase(),
        questions=questions,
        results_path=output_path,
    )

    assert len(results) == len(MODES) * len(questions)
    assert {(item["mode"], item["question_id"]) for item in results} == {
        (mode, question["id"])
        for mode in MODES
        for question in questions
    }
    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(persisted) == len(results)
    assert all("metrics" in item and "passed" in item for item in persisted)


def test_evaluation_corpus_builds_a_searchable_persistent_index(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Index the policy corpus with evaluation settings and preserve document names."""
    import evaluation.runner

    monkeypatch.setattr(evaluation.runner, "EVALUATION_STORAGE", tmp_path / "evaluation-index")
    settings = Settings(retrieval_mode="keyword")
    index = _load_evaluation_index(settings)
    evidence = index.search(
        "cumulative GPA academic warning",
        top_k=settings.top_k,
        mode=settings.retrieval_mode,
    )

    assert index.counts()["documents"] == 20
    assert evidence
    assert any(chunk.doc_name == "academic_probation.txt" for chunk in evidence)
