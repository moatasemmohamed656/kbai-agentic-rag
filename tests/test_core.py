"""Tests shared core contracts."""

import unittest
from unittest.mock import patch

from core.base_agent import AgentResult, BaseAgent
from core.errors import AgentError, StateError
from core.events import EventLog
from core.state import AgentState


class SuccessfulAgent(BaseAgent):
    """Provides a successful test agent."""

    name = "successful"

    def run(self, state: AgentState) -> AgentResult:
        """Return a valid agent result."""
        return AgentResult(agent_name=self.name, output={"answer": state.question})


class FailingAgent(BaseAgent):
    """Provides a failing test agent."""

    name = "failing"

    def run(self, state: AgentState) -> AgentResult:
        """Raise an unexpected error."""
        raise ValueError("test failure")


class CoreContractTests(unittest.TestCase):
    """Verifies shared core behavior."""

    def test_state_merge_accepts_known_fields_and_rejects_unknown_fields(self) -> None:
        """Ensure state updates are validated."""
        state = AgentState(session_id="session", question="question")
        state.merge({"route": "knowledge", "retrieval_attempts": 1})
        self.assertEqual(state.route, "knowledge")
        self.assertEqual(state.retrieval_attempts, 1)
        with self.assertRaises(StateError):
            state.merge({"unknown": "value"})

    def test_event_log_assigns_ordered_steps_and_serializes(self) -> None:
        """Ensure execution events are ordered and serializable."""
        log = EventLog()
        events = [log.record("router", "ok", "routed", 1.0), log.record("planner", "ok", "planned", 2.0), log.record("retriever", "skipped", "not needed", 0.0)]
        self.assertEqual([event.step for event in events], [1, 2, 3])
        self.assertTrue(all(isinstance(event, dict) for event in log.to_dicts()))

    def test_execute_reports_success_and_wraps_unexpected_errors(self) -> None:
        """Ensure agent execution normalizes outcomes."""
        state = AgentState(session_id="session", question="question")
        self.assertTrue(SuccessfulAgent().execute(state).ok)
        with patch("core.base_agent.AgentError", wraps=AgentError) as agent_error:
            result = FailingAgent().execute(state)
        agent_error.assert_called_once_with("test failure")
        self.assertFalse(result.ok)
        self.assertEqual(result.agent_name, "failing")
        self.assertEqual(result.error, "test failure")
