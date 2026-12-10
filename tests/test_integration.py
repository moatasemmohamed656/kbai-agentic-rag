"""Tests Level 3 wiring with temporary stub agents."""

import io
import unittest
from contextlib import redirect_stdout

from app.container import build_supervisor
from app.main import main
from config.settings import load_settings
from core.state import AgentState


class IntegrationTests(unittest.TestCase):
    """Verifies settings, wiring, and the CLI entry point."""

    def test_settings_defaults_are_valid(self) -> None:
        """Load the default settings."""
        self.assertEqual(load_settings().top_k, 5)

    def test_settings_rejects_invalid_values(self) -> None:
        """Reject invalid settings values and unknown overrides."""
        with self.assertRaises(ValueError):
            load_settings({"chunk_overlap": 800})
        with self.assertRaises(ValueError):
            load_settings({"retrieval_mode": "unknown"})
        with self.assertRaises(ValueError):
            load_settings({"unknown": "value"})

    def test_end_to_end_with_stubs(self) -> None:
        """Run the full pipeline with temporary agents."""
        state, log = build_supervisor().run(AgentState(session_id="test", question="question"))
        self.assertEqual(state.final_status, "answered")
        self.assertEqual(state.answer, "stub answer")
        self.assertEqual(state.citations, ["stub-1"])
        self.assertEqual([event.agent_name for event in log.events], ["router", "planner", "query_rewriter", "retriever", "reranker", "grader", "generator", "verifier"])

    def test_main_returns_zero_on_answer(self) -> None:
        """Return success for an answered command-line request."""
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--question", "test"]), 0)

    def test_main_rejects_bad_top_k(self) -> None:
        """Return a configuration error for invalid top_k."""
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--question", "x", "--top-k", "0"]), 2)
