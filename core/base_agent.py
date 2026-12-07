"""Defines the base agent contract."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from core.errors import AgentError, RagError
from core.state import AgentState


@dataclass
class AgentResult:
    """Represents an agent execution result."""

    agent_name: str
    output: dict[str, Any] = field(default_factory=dict)
    decision_summary: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Return whether the agent completed without an error."""
        return self.error is None


class BaseAgent(ABC):
    """Base agent that returns updates; only the Supervisor merges state."""

    name: str

    @abstractmethod
    def run(self, state: AgentState) -> AgentResult:
        """Run the agent without mutating shared state."""

    def execute(self, state: AgentState) -> AgentResult:
        """Run the agent and convert failures into result errors."""
        try:
            return self.run(state)
        except RagError as error:
            return AgentResult(agent_name=self.name, error=str(error))
        except Exception as error:
            wrapped_error = AgentError(str(error))
            return AgentResult(agent_name=self.name, error=str(wrapped_error))
