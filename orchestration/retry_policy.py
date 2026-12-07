"""Defines execution retry limits."""

from dataclasses import dataclass

from core.state import AgentState


@dataclass(frozen=True)
class RetryPolicy:
    """Stores limits for one supervised request."""

    max_retrieval_rounds: int = 3
    max_verification_revisions: int = 2
    max_agent_retries: int = 1
    max_total_steps: int = 30

    def __post_init__(self) -> None:
        """Validate that every limit is a positive integer."""
        for value in (
            self.max_retrieval_rounds,
            self.max_verification_revisions,
            self.max_agent_retries,
            self.max_total_steps,
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Retry policy values must be integers greater than or equal to 1.")

    def can_retrieve(self, state: AgentState) -> bool:
        """Return whether another retrieval round is available."""
        return state.retrieval_attempts < self.max_retrieval_rounds

    def can_revise(self, state: AgentState, revisions_done: int) -> bool:
        """Return whether another verification revision is available."""
        return revisions_done < self.max_verification_revisions

    def within_step_limit(self, step_count: int) -> bool:
        """Return whether one more agent execution may start."""
        return step_count < self.max_total_steps
