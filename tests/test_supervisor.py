"""Tests Supervisor behavior with stub agents."""

import unittest
from typing import Any

from core.base_agent import AgentResult, BaseAgent
from core.state import AgentState
from orchestration.retry_policy import RetryPolicy
from orchestration.supervisor import Supervisor
from orchestration.transitions import GENERATOR, GRADER, PLANNER, QUERY_REWRITER, RERANKER, RETRIEVER, ROUTER, VERIFIER


class StubAgent(BaseAgent):
    """Returns scripted results for Supervisor tests."""

    def __init__(self, name: str, script: list[AgentResult | Exception]) -> None:
        """Store a finite result script."""
        self.name = name
        self._script = script
        self.calls = 0

    def run(self, state: AgentState) -> AgentResult:
        """Return the next scripted result or raise its error."""
        item = self._script[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def result(agent_name: str, output: dict[str, Any] | None = None) -> AgentResult:
    """Build a successful scripted result."""
    return AgentResult(agent_name=agent_name, output=output or {})


class SupervisorTests(unittest.TestCase):
    """Verifies Supervisor routing, limits, and failures."""

    def state(self) -> AgentState:
        """Create a state for one test workflow."""
        return AgentState(session_id="test", question="question")

    def general_agents(self, verifier_results: list[AgentResult | Exception] | None = None) -> dict[str, StubAgent]:
        """Create agents for the general route."""
        return {
            ROUTER: StubAgent(ROUTER, [result(ROUTER, {"route": "general"})]),
            GENERATOR: StubAgent(GENERATOR, [result(GENERATOR, {"answer": "answer"})]),
            VERIFIER: StubAgent(VERIFIER, verifier_results or [result(VERIFIER, {"verification": {"status": "pass"}})]),
        }

    def knowledge_agents(self, complexity: str, grader_results: list[AgentResult], verifier_results: list[AgentResult] | None = None) -> dict[str, StubAgent]:
        """Create agents for a knowledge route."""
        agents = self.general_agents(verifier_results)
        agents[ROUTER] = StubAgent(ROUTER, [result(ROUTER, {"route": "knowledge", "complexity": complexity})])
        agents[PLANNER] = StubAgent(PLANNER, [result(PLANNER, {"subquestions": ["part"]})])
        agents[QUERY_REWRITER] = StubAgent(QUERY_REWRITER, [result(QUERY_REWRITER, {"executed_queries": ["query"]}), result(QUERY_REWRITER, {"executed_queries": ["query-two"]}), result(QUERY_REWRITER, {"executed_queries": ["query-three"]})])
        agents[RETRIEVER] = StubAgent(RETRIEVER, [result(RETRIEVER), result(RETRIEVER), result(RETRIEVER)])
        agents[RERANKER] = StubAgent(RERANKER, [result(RERANKER), result(RERANKER), result(RERANKER)])
        agents[GRADER] = StubAgent(GRADER, grader_results)
        return agents

    def test_general_question_is_answered(self) -> None:
        """Route general requests directly to generation and verification."""
        agents = self.general_agents()
        final_state, log = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual([event.agent_name for event in log.events], [ROUTER, GENERATOR, VERIFIER])

    def test_simple_knowledge_question_skips_planner(self) -> None:
        """Skip planning for simple knowledge requests."""
        agents = self.knowledge_agents("simple", [result(GRADER, {"grading": {"status": "sufficient"}})])
        final_state, _ = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual(agents[PLANNER].calls, 0)

    def test_complex_knowledge_question_calls_planner(self) -> None:
        """Call planning for complex knowledge requests."""
        agents = self.knowledge_agents("complex", [result(GRADER, {"grading": {"status": "sufficient"}})])
        final_state, _ = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual(agents[PLANNER].calls, 1)

    def test_grader_insufficient_then_sufficient_retrieves_twice(self) -> None:
        """Retry retrieval after an insufficient grading result."""
        agents = self.knowledge_agents("simple", [result(GRADER, {"grading": {"status": "insufficient"}}), result(GRADER, {"grading": {"status": "sufficient"}})])
        final_state, _ = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual(final_state.retrieval_attempts, 2)
        self.assertEqual(agents[RETRIEVER].calls, 2)

    def test_grader_always_insufficient_exhausts_retrievals(self) -> None:
        """Stop when all retrieval rounds are insufficient."""
        policy = RetryPolicy(max_retrieval_rounds=3)
        agents = self.knowledge_agents("simple", [result(GRADER, {"grading": {"status": "insufficient"}})] * 3)
        final_state, _ = Supervisor(agents, policy).run(self.state())
        self.assertEqual(final_state.final_status, "insufficient_evidence")
        self.assertEqual(agents[RETRIEVER].calls, policy.max_retrieval_rounds)

    def test_verifier_revise_once_then_pass_runs_generator_twice(self) -> None:
        """Regenerate after one revision request."""
        agents = self.general_agents([result(VERIFIER, {"verification": {"status": "revise"}}), result(VERIFIER, {"verification": {"status": "pass"}})])
        agents[GENERATOR] = StubAgent(GENERATOR, [result(GENERATOR, {"answer": "first"}), result(GENERATOR, {"answer": "second"})])
        final_state, _ = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual(agents[GENERATOR].calls, 2)

    def test_verifier_revise_forever_fails_after_revision_limit(self) -> None:
        """Stop after exhausting verification revisions."""
        policy = RetryPolicy(max_verification_revisions=2)
        agents = self.general_agents([result(VERIFIER, {"verification": {"status": "revise"}})] * 3)
        agents[GENERATOR] = StubAgent(GENERATOR, [result(GENERATOR, {"answer": "draft"})] * 3)
        final_state, _ = Supervisor(agents, policy).run(self.state())
        self.assertEqual(final_state.final_status, "failed")
        self.assertEqual(agents[GENERATOR].calls, 3)

    def test_router_clarification_stops_workflow(self) -> None:
        """Stop immediately when routing requests clarification."""
        agents = self.general_agents()
        agents[ROUTER] = StubAgent(ROUTER, [result(ROUTER, {"route": "clarification", "answer": "clarify"})])
        final_state, log = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "clarification")
        self.assertEqual([event.agent_name for event in log.events], [ROUTER])

    def test_agent_error_once_then_success_is_retried(self) -> None:
        """Retry an agent that fails once."""
        agents = self.general_agents()
        agents[GENERATOR] = StubAgent(GENERATOR, [ValueError("temporary"), result(GENERATOR, {"answer": "answer"})])
        final_state, log = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "answered")
        self.assertEqual([event.status for event in log.events], ["ok", "error", "ok", "ok"])

    def test_agent_always_errors_fails_workflow(self) -> None:
        """Fail when an agent exhausts its retry allowance."""
        agents = self.general_agents()
        agents[GENERATOR] = StubAgent(GENERATOR, [ValueError("failure"), ValueError("failure")])
        final_state, _ = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "failed")

    def test_step_limit_fails_long_path(self) -> None:
        """Stop before a third execution when the cap is two."""
        final_state, _ = Supervisor(self.general_agents(), RetryPolicy(max_total_steps=2)).run(self.state())
        self.assertEqual(final_state.final_status, "failed")

    def test_unknown_route_records_transition_error(self) -> None:
        """Record an error when Router returns an unsupported route."""
        agents = self.general_agents()
        agents[ROUTER] = StubAgent(ROUTER, [result(ROUTER, {"route": "unsupported"})])
        final_state, log = Supervisor(agents).run(self.state())
        self.assertEqual(final_state.final_status, "failed")
        self.assertEqual(log.events[-1].status, "error")

    def test_retry_policy_rejects_zero_retrieval_rounds(self) -> None:
        """Reject invalid retry policy values."""
        with self.assertRaises(ValueError):
            RetryPolicy(max_retrieval_rounds=0)
