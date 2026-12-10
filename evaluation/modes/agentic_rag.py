"""Run the complete application Supervisor workflow."""

from typing import Any

from agents.retriever import SearchBackend
from app.container import build_supervisor
from config.settings import Settings
from core.state import AgentState
from evaluation.modes import ModeResult
from llm.client import GeminiClientProtocol


def run(
    question: dict[str, Any],
    settings: Settings,
    llm: GeminiClientProtocol,
    knowledge_base: SearchBackend,
) -> ModeResult:
    """Run one question through the real Supervisor using injected dependencies."""
    supervisor = build_supervisor(
        settings,
        knowledge_base=knowledge_base,
        llm=llm,
    )
    state = AgentState(
        session_id=f"evaluation-{question['id']}",
        question=question["question"],
        chat_history=list(question.get("history", [])),
    )
    final_state, events = supervisor.run(state)
    return ModeResult(
        actual=final_state.answer or "",
        citations=list(final_state.citations),
        evidence=list(final_state.ranked_evidence or final_state.candidates),
        agent_calls=len(events.events),
        retrieval_rounds=final_state.retrieval_attempts,
    )
