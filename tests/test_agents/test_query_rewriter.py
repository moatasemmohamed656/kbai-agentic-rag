"""Unit tests for the Query Rewriter. These use a fake LLM and do not need a model."""

import json

import pytest

from agents.query_rewriter import (
    QueryRewriterAgent,
    fallback_resolve,
    filter_duplicates,
    normalize_query,
    parse_llm_output,
)
from core.errors import ValidationError
from core.state import AgentState


class FakeLLM:
    """Returns a canned response or raises a canned error."""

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
    base = {"session_id": "s1", "question": "What is the thesis deadline?"}
    base.update(overrides)
    return AgentState(**base)


def llm_json(resolved: str, queries: list[str], reason: str = "test") -> str:
    return json.dumps({"resolved_question": resolved, "rewritten_queries": queries, "reason": reason})


# ---- Normalization and duplicates ----

def test_normalize_lowercases_strips_punctuation_and_collapses_spaces():
    assert normalize_query("  What's the   DEADLINE?? ") == "what s the deadline"


def test_filter_duplicates_drops_previously_executed_queries():
    fresh, dropped = filter_duplicates(
        ["Thesis deadline?", "thesis submission date"],
        executed=["thesis deadline"],
    )
    assert fresh == ["thesis submission date"]
    assert dropped == 1


def test_agent_returns_empty_pending_when_all_candidates_are_duplicates():
    llm = FakeLLM(llm_json("thesis deadline", ["thesis deadline", "Thesis Deadline!"]))
    state = make_state(executed_queries=["thesis deadline"])
    result = QueryRewriterAgent(llm).execute(state)
    assert result.ok
    assert result.output["pending_queries"] == []
    assert "already tried" in result.decision_summary


# ---- LLM output handling ----

def test_agent_accepts_json_wrapped_in_code_fence():
    raw = "```json\n" + llm_json("thesis deadline", ["thesis submission deadline"]) + "\n```"
    result = QueryRewriterAgent(FakeLLM(raw)).execute(make_state())
    assert result.output["pending_queries"] == ["thesis submission deadline"]
    assert "via llm" in result.decision_summary


def test_invalid_json_falls_back_without_error():
    result = QueryRewriterAgent(FakeLLM("not json at all")).execute(make_state())
    assert result.ok
    assert result.output["pending_queries"]
    assert "via fallback" in result.decision_summary


def test_llm_exception_falls_back_without_error():
    result = QueryRewriterAgent(FakeLLM(error=TimeoutError("slow"))).execute(make_state())
    assert result.ok
    assert "via fallback" in result.decision_summary


def test_no_llm_configured_uses_fallback():
    result = QueryRewriterAgent(llm=None).execute(make_state())
    assert result.ok
    assert "via fallback" in result.decision_summary


@pytest.mark.parametrize(
    "bad_payload",
    [
        json.dumps(["not", "an", "object"]),
        json.dumps({"resolved_question": "", "rewritten_queries": ["x"]}),
        json.dumps({"resolved_question": "q", "rewritten_queries": "x"}),
        json.dumps({"resolved_question": "q", "rewritten_queries": [1, 2]}),
        json.dumps({"resolved_question": "q", "rewritten_queries": ["   "]}),
    ],
)
def test_parser_rejects_malformed_payloads(bad_payload):
    with pytest.raises(ValidationError):
        parse_llm_output(bad_payload)


# ---- Follow-up resolution ----
def test_fallback_query_uses_resolved_follow_up_topic():
    history = [{"role": "user", "content": "What are the thesis requirements?"}]
    state = make_state(question="What about its deadline?", chat_history=history)

    result = QueryRewriterAgent(llm=None).execute(state)

    queries = result.output["pending_queries"]
    assert any("thesis" in q and "deadline" in q for q in queries)
    assert "its" not in queries[0].split()


def test_follow_up_is_resolved_from_session_history():
    history = [
        {"role": "user", "content": "What are the thesis requirements?"},
        {"role": "assistant", "content": "A 60-page thesis with a defense."},
    ]
    llm = FakeLLM(llm_json("thesis submission deadline", ["thesis submission deadline"]))
    state = make_state(question="What about its deadline?", chat_history=history)

    result = QueryRewriterAgent(llm).execute(state)

    assert result.output["resolved_question"] == "thesis submission deadline"
    assert "What are the thesis requirements?" in llm.prompts[0]


def test_fallback_resolve_adds_prior_user_turn_for_pronoun_follow_up():
    history = [{"role": "user", "content": "What are the thesis requirements?"}]
    resolved = fallback_resolve("What about its deadline?", history)
    assert "thesis requirements" in resolved


def test_fallback_resolve_leaves_standalone_question_alone():
    history = [{"role": "user", "content": "What are the thesis requirements?"}]
    question = "How do I register for a parking permit at the main campus gate?"
    assert fallback_resolve(question, history) == question


def test_history_from_other_session_is_not_used():
    # Session scoping comes from state: the Rewriter only sees the state it is given.
    state_a = make_state(session_id="a", chat_history=[{"role": "user", "content": "thesis rules"}])
    state_b = make_state(session_id="b", question="What about its deadline?", chat_history=[])
    result = QueryRewriterAgent(llm=None).execute(state_b)
    assert "thesis" not in result.output["resolved_question"]


# ---- Failure-driven reformulation ----

def test_missing_information_drives_fallback_queries():
    state = make_state(
        subquestions=["thesis rules"],
        executed_queries=["thesis rules"],
        grading={"missing_information": ["submission deadline"]},
    )
    result = QueryRewriterAgent(llm=None).execute(state)
    queries = result.output["pending_queries"]
    assert any("submission" in q and "deadline" in q for q in queries)
    assert "thesis rules" not in [normalize_query(q) for q in queries]