"""Run one retrieval and one grounded generation pass."""

from typing import Any, Protocol

from agents.generator import GeneratorAgent
from agents.retriever import SearchBackend
from agents.retriever import RetrieverAgent
from config.settings import Settings
from core.state import AgentState
from evaluation.modes import ModeResult


class JsonGenerator(Protocol):
    """Describe the JSON generation interface required by the generator."""

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]: ...

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str: ...


def run(
    question: dict[str, Any],
    settings: Settings,
    llm: JsonGenerator,
    knowledge_base: SearchBackend,
) -> ModeResult:
    """Retrieve once, then generate an answer from the returned evidence."""
    state = AgentState(
        session_id=f"evaluation-{question['id']}",
        question=question["question"],
        chat_history=list(question.get("history", [])),
        route="knowledge",
    )
    retriever = RetrieverAgent(
        index=knowledge_base,
        top_k=settings.top_k,
        mode=settings.retrieval_mode,
    )
    retrieval = retriever.execute(state)
    if not retrieval.ok:
        raise RuntimeError(retrieval.error or "Traditional retrieval failed.")
    state.merge(retrieval.output)

    generated = GeneratorAgent(llm).execute(state)
    if not generated.ok:
        raise RuntimeError(generated.error or "Traditional answer generation failed.")
    state.merge(generated.output)
    return ModeResult(
        actual=state.answer or "",
        citations=list(state.citations),
        evidence=list(state.ranked_evidence or state.candidates),
        agent_calls=2,
        retrieval_rounds=1,
    )
