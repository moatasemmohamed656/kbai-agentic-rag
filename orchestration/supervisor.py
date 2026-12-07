"""Defines the supervised agent execution loop."""

from time import perf_counter

from core.base_agent import AgentResult, BaseAgent
from core.events import EventLog
from core.state import AgentState
from orchestration.retry_policy import RetryPolicy
from orchestration.transitions import END, GENERATOR, GRADER, QUERY_REWRITER, RETRIEVER, ROUTER, VERIFIER, next_agent


class Supervisor:
    """Runs agents and alone merges their output into shared state.

    A Router clarification must place its clarification text in the `answer`
    output key, because that is the available state field for response text.
    """

    def __init__(self, agents: dict[str, BaseAgent], policy: RetryPolicy | None = None) -> None:
        """Initialize the Supervisor with named agents and a retry policy."""
        self._agents = agents
        self._policy = policy or RetryPolicy()

    def run(self, state: AgentState) -> tuple[AgentState, EventLog]:
        """Run the workflow and return its final state and event log."""
        event_log = EventLog()
        current_agent = ROUTER
        revisions_done = 0
        step_count = 0

        while current_agent != END:
            if not self._policy.within_step_limit(step_count):
                state.merge({"final_status": "failed"})
                break

            if current_agent == RETRIEVER:
                if not self._policy.can_retrieve(state):
                    state.merge({"final_status": "insufficient_evidence"})
                    break
                state.merge({"retrieval_attempts": state.retrieval_attempts + 1})

            result = self._execute_with_retries(current_agent, state, event_log, step_count)
            step_count += result[1]
            agent_result = result[0]
            if agent_result is None:
                state.merge({"final_status": "failed"})
                break

            state.merge(agent_result.output)

            if current_agent == ROUTER and state.route == "clarification":
                state.merge({"final_status": "clarification"})
                break

            if current_agent == VERIFIER:
                verification_status = state.verification.get("status")
                if verification_status == "pass":
                    state.merge({"final_status": "answered"})
                    break
                if verification_status == "revise":
                    if self._policy.can_revise(state, revisions_done):
                        revisions_done += 1
                        current_agent = GENERATOR
                        continue
                    state.merge({"final_status": "failed"})
                    break
                if verification_status == "retrieve_more":
                    if self._policy.can_retrieve(state):
                        current_agent = QUERY_REWRITER
                        continue
                    state.merge({"final_status": "insufficient_evidence"})
                    break

            if current_agent == GRADER and state.grading.get("status") == "insufficient":
                if self._policy.can_retrieve(state):
                    current_agent = QUERY_REWRITER
                    continue
                state.merge({"final_status": "insufficient_evidence"})
                break

            try:
                current_agent = next_agent(current_agent, state)
            except ValueError as error:
                event_log.record(current_agent, "error", "transition failed", 0.0, str(error))
                state.merge({"final_status": "failed"})
                break

        if state.final_status is None:
            state.merge({"final_status": "failed"})
            event_log.record("supervisor", "error", "workflow ended without a final status", 0.0)
        return state, event_log

    def _execute_with_retries(self, agent_name: str, state: AgentState, event_log: EventLog, step_count: int) -> tuple[AgentResult | None, int]:
        """Execute one agent, recording its attempts and retrying failures."""
        attempts = 0
        for _ in range(self._policy.max_agent_retries + 1):
            if not self._policy.within_step_limit(step_count + attempts):
                return None, attempts
            started = perf_counter()
            agent = self._agents.get(agent_name)
            if agent is None:
                agent_result = AgentResult(agent_name=agent_name, error=f"Missing agent: {agent_name}")
            else:
                agent_result = agent.execute(state)
            duration_ms = (perf_counter() - started) * 1000
            attempts += 1
            if agent_result.error is not None:
                event_log.record(agent_name, "error", agent_result.decision_summary, duration_ms, agent_result.error)
                continue
            event_log.record(agent_name, "ok", agent_result.decision_summary, duration_ms)
            return agent_result, attempts
        return None, attempts
