"""Test Gemini client and LLM-backed agents without network calls."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agents.grader import GraderAgent
from agents.generator import GeneratorAgent
from agents.router import RouterAgent
from agents.verifier import VerifierAgent
from app.container import build_supervisor
from core.errors import LLMError, ValidationError
from core.state import AgentState, EvidenceChunk
from core.validation import parse_json_object
from llm.client import GeminiClient


class FakeGemini:
    """Return scripted JSON and text outputs and record calls."""

    def __init__(
        self,
        json_responses: list[dict[str, object]] | None = None,
        text_responses: list[str] | None = None,
    ) -> None:
        self.json_responses = list(json_responses or [])
        self.text_responses = list(text_responses or [])
        self.json_calls: list[tuple[str, str | None]] = []
        self.text_calls: list[tuple[str, str | None]] = []

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, object]:
        self.json_calls.append((prompt, system_instruction))
        return self.json_responses.pop(0)

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str:
        self.text_calls.append((prompt, system_instruction))
        return self.text_responses.pop(0)

    def complete(self, prompt: str) -> str:
        """Provide the completion interface expected by existing agents."""
        return self.generate_text(prompt)


def make_chunk(chunk_id: str = "chunk-1") -> EvidenceChunk:
    """Create one representative evidence chunk."""
    return EvidenceChunk(chunk_id, "doc-1", "guide.txt", 2, "The deadline is May 15.")


def make_state(**overrides: object) -> AgentState:
    """Create a question state with optional overrides."""
    values: dict[str, object] = {
        "session_id": "test-session",
        "question": "When is the deadline?",
    }
    values.update(overrides)
    return AgentState(**values)  # type: ignore[arg-type]


def test_parse_json_object_strips_json_fence() -> None:
    """Parse an object inside a JSON code fence."""
    assert parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}


def test_parse_json_object_rejects_top_level_list() -> None:
    """Reject valid JSON that is not an object."""
    with pytest.raises(ValidationError, match="JSON object"):
        parse_json_object('["not", "an object"]')


def test_gemini_client_requires_api_key_without_injected_client() -> None:
    """Do not create a real SDK client when its API key is missing."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(LLMError, match="GEMINI_API_KEY"):
            GeminiClient("test-model")


def test_gemini_client_uses_injected_client_and_system_instruction() -> None:
    """Call the SDK-compatible fake and return generated text."""
    calls: list[dict[str, object]] = []

    def generate_content(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(text="  generated text  ")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    result = GeminiClient("test-model", client=client).generate_text("prompt", "system")
    assert result == "generated text"
    assert calls == [{
        "model": "test-model",
        "contents": "prompt",
        "config": {"system_instruction": "system"},
    }]


def test_router_returns_error_for_invalid_route() -> None:
    """Reject a route outside the supported route set."""
    fake = FakeGemini([{
        "route": "unsupported",
        "decision_summary": "invalid",
        "clarification_question": "",
    }])
    result = RouterAgent(fake).execute(make_state())
    assert not result.ok
    assert "unsupported route" in (result.error or "")


def test_router_prompt_includes_document_names() -> None:
    """Include the live document names in the routing prompt."""
    fake = FakeGemini([{
        "route": "knowledge",
        "decision_summary": "Relevant document available.",
        "clarification_question": "",
    }])
    document_name = "f87bde85-project_elon_llm.pdf"
    result = RouterAgent(
        fake,
        document_names_provider=lambda: [document_name],
    ).execute(make_state())
    assert result.ok
    assert document_name in fake.json_calls[0][0]


def test_router_prompt_says_no_documents_when_provider_empty() -> None:
    """Make the lack of indexed documents explicit in the routing prompt."""
    fake = FakeGemini([{
        "route": "general",
        "decision_summary": "General question.",
        "clarification_question": "",
    }])
    result = RouterAgent(fake, document_names_provider=lambda: []).execute(make_state())
    assert result.ok
    assert "No documents are indexed." in fake.json_calls[0][0]


def test_router_without_provider_keeps_previous_behavior() -> None:
    """Run and validate a route when no document-name provider is configured."""
    fake = FakeGemini([{
        "route": "knowledge",
        "decision_summary": "Document-related question.",
        "clarification_question": "",
    }])
    result = RouterAgent(fake).execute(make_state())
    assert result.ok
    assert result.output["route"] == "knowledge"
    assert len(fake.json_calls) == 1


def test_grader_without_evidence_does_not_call_llm() -> None:
    """Report the question as missing information without an LLM request."""
    fake = FakeGemini()
    result = GraderAgent(fake).execute(make_state())
    assert result.ok
    assert result.output["grading"] == {
        "status": "insufficient",
        "accepted_chunk_ids": [],
        "missing_info": ["When is the deadline?"],
    }
    assert fake.json_calls == []


def test_grader_drops_unknown_chunk_ids() -> None:
    """Keep accepted identifiers only when they exist in evidence."""
    fake = FakeGemini([{
        "status": "sufficient",
        "accepted_chunk_ids": ["chunk-1", "unknown", "chunk-1"],
        "missing_info": [],
    }])
    state = make_state(candidates=[make_chunk()])
    result = GraderAgent(fake).execute(state)
    assert result.ok
    assert result.output["grading"]["accepted_chunk_ids"] == ["chunk-1"]


def test_generator_drops_invalid_citations() -> None:
    """Discard citations that do not refer to supplied evidence."""
    fake = FakeGemini([{
        "answer": "The deadline is May 15.",
        "citations": ["chunk-1", "unknown"],
    }])
    state = make_state(route="knowledge", candidates=[make_chunk()])
    result = GeneratorAgent(fake).execute(state)
    assert result.ok
    assert result.output == {"answer": "The deadline is May 15.", "citations": ["chunk-1"]}


def test_generator_general_route_has_no_citations() -> None:
    """Generate general knowledge text without document citations."""
    fake = FakeGemini(text_responses=["A general answer."])
    result = GeneratorAgent(fake).execute(make_state(route="general"))
    assert result.ok
    assert result.output == {"answer": "A general answer.", "citations": []}
    assert "not document-grounded" in result.decision_summary


def test_verifier_applies_deterministic_checks_before_llm() -> None:
    """Short-circuit for empty grounded answers and invalid citations."""
    fake = FakeGemini()
    verifier = VerifierAgent(fake)

    empty_answer = verifier.execute(make_state(route="knowledge", candidates=[make_chunk()]))
    assert empty_answer.output["verification"]["status"] == "retrieve_more"

    bad_citation = verifier.execute(
        make_state(route="knowledge", answer="An answer.", citations=["unknown"], candidates=[make_chunk()])
    )
    assert bad_citation.output["verification"]["status"] == "revise"
    assert fake.json_calls == []


def test_fake_gemini_supervisor_run_finishes_answered() -> None:
    """Run real router, generator, and verifier using only the fake client."""
    fake = FakeGemini(
        json_responses=[
            {
                "route": "general",
                "decision_summary": "General question.",
                "clarification_question": "",
            },
            {"status": "pass", "reason": "Answer is appropriate."},
        ],
        text_responses=["A general answer."],
    )
    with patch("app.container.make_llm_client", return_value=fake):
        final_state, _ = build_supervisor().run(make_state())
    assert final_state.final_status == "answered"
    assert final_state.answer == "A general answer."
