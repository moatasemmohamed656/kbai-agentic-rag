
import unittest

from agents.router import RouterAgent
from core.state import AgentState


class TestRouterAgent(unittest.TestCase):

    def test_general(self):

        router = RouterAgent(
            llm=lambda prompt: '{"route": "general", "summary": "Greeting."}'
        )

        state = AgentState(
            session_id="test-1",
            question="Hello, how are you?"
        )

        result = router.execute(state)

        self.assertTrue(result.ok)
        self.assertEqual(result.output["route"], "general")

    def test_knowledge(self):

        router = RouterAgent(
            llm=lambda prompt: '{"route": "knowledge", "summary": "Document question."}'
        )

        state = AgentState(
            session_id="test-2",
            question="Summarize the uploaded document."
        )

        result = router.execute(state)

        self.assertTrue(result.ok)
        self.assertEqual(result.output["route"], "knowledge")

    def test_clarification(self):

        router = RouterAgent(
            llm=lambda prompt: '{"route": "clarification", "summary": "Unclear question."}'
        )

        state = AgentState(
            session_id="test-3",
            question="Explain it."
        )

        result = router.execute(state)

        self.assertTrue(result.ok)
        self.assertEqual(
            result.output["route"],
            "clarification"
        )

    def test_empty_question(self):

        router = RouterAgent(llm=lambda prompt: "")

        state = AgentState(
            session_id="test-4",
            question=""
        )

        result = router.execute(state)

        self.assertEqual(
            result.output["route"],
            "clarification"
        )

    def test_invalid_response(self):

        router = RouterAgent(
            llm=lambda prompt: "Invalid response"
        )

        state = AgentState(
            session_id="test-5",
            question="Hello"
        )

        result = router.execute(state)

        self.assertFalse(result.ok)

    def test_invalid_route(self):

        router = RouterAgent(
            llm=lambda prompt: '{"route": "unknown", "summary": "Test."}'
        )

        state = AgentState(
            session_id="test-6",
            question="Hello"
        )

        result = router.execute(state)

        self.assertFalse(result.ok)

    def test_state_not_mutated(self):

        router = RouterAgent(
            llm=lambda prompt: '{"route": "general", "summary": "Greeting."}'
        )

        state = AgentState(
            session_id="test-7",
            question="Hello"
        )

        before = state.to_dict()

        router.execute(state)

        self.assertEqual(before, state.to_dict())


if __name__ == "__main__":
    unittest.main()
