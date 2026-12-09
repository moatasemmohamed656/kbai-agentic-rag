"""Unit tests for the Planner. These use a fake LLM and do not need a model."""

import json

import pytest

from agents.planner import (
    PlannerAgent,
    clean_subquestions,
    fallback_split,
    parse_planner_output,
    should_plan,
)
from core.errors import ValidationError
from core.state import AgentState


class FakeLLM:
    def __init__(self, response: str | None = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.response


def make_state(**overrides) -> AgentState:
    base = {
        "session_id": "s1",
        "question": "Compare the thesis deadline rules and the defense requirements for graduate students",
        "route": "knowledge",
        "complexity": "complex",
    }
    base.update(overrides)
    return AgentState(**base)


def llm_json(subquestions: list[str]) -> str:
    return json.dumps({"subquestions": subquestions})


# ---- Gating ----

@pytest.mark.parametrize(
    "route, complexity",
    [("general", "complex"), ("clarification", "complex"), ("knowledge", "simple"), ("knowledge", None), (None, None)],
)
def test_gate_skips_non_complex_knowledge_requests(route, complexity):
    llm = FakeLLM(llm_json(["should not be used"]))
    result = PlannerAgent(llm).execute(make_state(route=route, complexity=complexity))
    assert result.ok
    assert result.output == {"subquestions": []}
    assert llm.prompts == []  # the LLM is never called when the gate is closed


def test_should_plan_only_for_knowledge_and_complex():
    assert should_plan("knowledge", "complex")
    assert not should_plan("knowledge", "simple")
    assert not should_plan("general", "complex")


# ---- LLM path ----

def test_llm_subquestions_are_used():
    subs = ["thesis deadline rules", "graduate defense requirements"]
    result = PlannerAgent(FakeLLM(llm_json(subs))).execute(make_state())
    assert result.output["subquestions"] == subs
    assert "via llm" in result.decision_summary


def test_llm_empty_list_means_direct_retrieval_not_fallback():
    llm = FakeLLM(llm_json([]))
    result = PlannerAgent(llm).execute(make_state())
    assert result.output["subquestions"] == []
    assert "via llm" in result.decision_summary


def test_code_fenced_json_is_accepted():
    raw = "```json\n" + llm_json(["a b c", "d e f"]) + "\n```"
    assert parse_planner_output(raw, "original question here") == ["a b c", "d e f"]


def test_question_repeated_as_subquestion_is_removed():
    original = "What is the thesis deadline?"
    subs = ["What is the thesis deadline?", "thesis defense rules"]
    assert clean_subquestions(subs, original) == ["thesis defense rules"]


def test_subquestions_are_capped():
    subs = [f"subquestion number {i}" for i in range(10)]
    result = PlannerAgent(FakeLLM(llm_json(subs))).execute(make_state())
    assert len(result.output["subquestions"]) == 4


def test_whitespace_and_empty_items_are_cleaned():
    subs = ["  thesis   deadline  ", "", "   ", "defense rules"]
    assert clean_subquestions(subs, "something else entirely") == ["thesis deadline", "defense rules"]


def test_prompt_includes_conversation_history():
    history = [{"role": "user", "content": "What are the thesis requirements?"}]
    llm = FakeLLM(llm_json([]))
    PlannerAgent(llm).execute(make_state(chat_history=history))
    assert "What are the thesis requirements?" in llm.prompts[0]


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not json",
        json.dumps(["a list", "not an object"]),
        json.dumps({"subquestions": "a string"}),
        json.dumps({"subquestions": [1, 2]}),
        json.dumps({"other_key": ["x"]}),
    ],
)
def test_parser_rejects_malformed_payloads(bad_payload):
    with pytest.raises(ValidationError):
        parse_planner_output(bad_payload, "original")


# ---- Fallback path ----

def test_invalid_json_falls_back_without_error():
    result = PlannerAgent(FakeLLM("not json")).execute(make_state())
    assert result.ok
    assert "via fallback" in result.decision_summary


def test_llm_exception_falls_back_without_error():
    result = PlannerAgent(FakeLLM(error=TimeoutError("slow"))).execute(make_state())
    assert result.ok
    assert "via fallback" in result.decision_summary


def test_no_llm_uses_fallback_split():
    question = "What is the thesis deadline for masters students? What are the defense requirements?"
    result = PlannerAgent(llm=None).execute(make_state(question=question))
    assert len(result.output["subquestions"]) == 2


def test_fallback_split_handles_semicolons_and_as_well_as():
    question = "Explain the library borrowing limits; explain the late return penalties as well as the renewal process"
    parts = fallback_split(question)
    assert len(parts) == 3


def test_fallback_split_returns_empty_when_no_clean_boundary():
    assert fallback_split("What is the thesis deadline for masters students") == []


def test_fallback_split_ignores_very_short_fragments():
    # "Why?" has one word, so it is dropped and only one part remains.
    assert fallback_split("Why? Explain the complete graduate thesis submission procedure in detail") == []