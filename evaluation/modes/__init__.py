"""Evaluation mode result types."""

from dataclasses import dataclass, field

from core.state import EvidenceChunk


@dataclass
class ModeResult:
    """Capture a mode's answer, evidence, and execution counts."""

    actual: str
    citations: list[str] = field(default_factory=list)
    evidence: list[EvidenceChunk] = field(default_factory=list)
    agent_calls: int = 0
    retrieval_rounds: int = 0