"""Defines shared agent state."""

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from core.errors import StateError


@dataclass
class EvidenceChunk:
    """Represents one retrieved evidence chunk."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page: int | None
    text: str
    score: float = 0.0


@dataclass
class AgentState:
    """Stores the shared state for one agentic request."""

    session_id: str
    question: str
    chat_history: list[dict[str, str]] = field(default_factory=list)
    route: str | None = None
    complexity: str | None = None
    subquestions: list[str] = field(default_factory=list)
    executed_queries: list[str] = field(default_factory=list)
    retrieval_attempts: int = 0
    candidates: list[EvidenceChunk] = field(default_factory=list)
    ranked_evidence: list[EvidenceChunk] = field(default_factory=list)
    grading: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    final_status: str | None = None
    resolved_question: str | None = None
    pending_queries: list[str] = field(default_factory=list)

    def merge(self, updates: dict[str, Any]) -> None:
        """Apply updates only to declared state fields."""
        valid_fields = {item.name for item in fields(self)}
        unknown_fields = set(updates) - valid_fields
        if unknown_fields:
            names = ", ".join(sorted(unknown_fields))
            raise StateError(f"Unknown state field(s): {names}")
        for name, value in updates.items():
            setattr(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable snapshot of the state."""
        return asdict(self)
