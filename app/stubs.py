"""TEMPORARY stand-in agents until real agents are merged."""

from core.base_agent import AgentResult, BaseAgent
from core.state import AgentState, EvidenceChunk


class Router(BaseAgent):
    """Temporarily routes every request as knowledge."""

    name = "router"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted route."""
        return AgentResult(self.name, {"route": "knowledge"})


class Planner(BaseAgent):
    """Temporarily creates one simple subquestion."""

    name = "planner"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted plan."""
        return AgentResult(self.name, {"complexity": "simple", "subquestions": [state.question]})


class QueryRewriter(BaseAgent):
    """Temporarily uses the original question as the query."""

    name = "query_rewriter"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted query update."""
        return AgentResult(self.name, {"executed_queries": [*state.executed_queries, state.question]})


class Retriever(BaseAgent):
    """Temporarily returns one evidence chunk."""

    name = "retriever"

    def run(self, state: AgentState) -> AgentResult:
        """Return scripted retrieved evidence."""
        chunk = EvidenceChunk("stub-1", "stub-doc", "stub.txt", 1, "stub evidence")
        return AgentResult(self.name, {"candidates": [chunk]})


class Reranker(BaseAgent):
    """Temporarily preserves candidate order."""

    name = "reranker"

    def run(self, state: AgentState) -> AgentResult:
        """Return scripted ranked evidence."""
        return AgentResult(self.name, {"ranked_evidence": state.candidates})


class Grader(BaseAgent):
    """Temporarily accepts the stub evidence."""

    name = "grader"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted grading result."""
        return AgentResult(self.name, {"grading": {"status": "sufficient", "accepted_chunk_ids": ["stub-1"], "missing_info": []}})


class Generator(BaseAgent):
    """Temporarily returns a fixed answer."""

    name = "generator"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted answer."""
        return AgentResult(self.name, {"answer": "stub answer", "citations": ["stub-1"]})


class Verifier(BaseAgent):
    """Temporarily approves every generated answer."""

    name = "verifier"

    def run(self, state: AgentState) -> AgentResult:
        """Return the scripted verification."""
        return AgentResult(self.name, {"verification": {"status": "pass", "reason": "stub"}})
