"""Run evaluation questions directly through the language model."""

from typing import Any, Protocol

from agents._prompts import format_history
from config.settings import Settings
from evaluation.modes import ModeResult


class TextGenerator(Protocol):
    """Describe the text generation interface used by this mode."""

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str: ...


def run(question: dict[str, Any], settings: Settings, llm: TextGenerator) -> ModeResult:
    """Answer one question without retrieval or document context."""
    del settings
    prompt = f"""Answer the question using general knowledge only. You have no access to documents.
If you cannot answer reliably, say so instead of inventing facts.

CONVERSATION:
{format_history(question.get("history", []))}

QUESTION:
{question["question"]}
"""
    answer = llm.generate_text(
        prompt,
        system_instruction="Answer concisely from general knowledge without claiming document support.",
    ).strip()
    return ModeResult(actual=answer, agent_calls=1)
