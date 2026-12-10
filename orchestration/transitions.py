"""Defines pure orchestration state transitions."""

from core.state import AgentState

ROUTER = "router"
PLANNER = "planner"
QUERY_REWRITER = "query_rewriter"
RETRIEVER = "retriever"
RERANKER = "reranker"
GRADER = "grader"
GENERATOR = "generator"
VERIFIER = "verifier"
END = "end"


def next_after_router(state: AgentState) -> str:
    """Select the agent after routing."""
    if state.route == "clarification":
        return END
    if state.route == "general":
        return GENERATOR
    if state.route == "knowledge":
        return PLANNER if state.complexity in (None, "complex") else QUERY_REWRITER
    raise ValueError(f"unknown route: {state.route}")


def next_after_planner(state: AgentState) -> str:
    """Select the agent after planning."""
    return QUERY_REWRITER


def next_after_rewriter(state: AgentState) -> str:
    """Select the agent after query rewriting."""
    return RETRIEVER


def next_after_retriever(state: AgentState) -> str:
    """Select the agent after retrieval."""
    return RERANKER


def next_after_reranker(state: AgentState) -> str:
    """Select the agent after reranking."""
    return GRADER


def next_after_grader(state: AgentState) -> str:
    """Select the agent after grading."""
    return GENERATOR if state.grading["status"] == "sufficient" else QUERY_REWRITER


def next_after_generator(state: AgentState) -> str:
    """Select the agent after generation."""
    return VERIFIER


def next_after_verifier(state: AgentState) -> str:
    """Select the agent after verification."""
    status = state.verification["status"]
    if status == "pass":
        return END
    if status == "revise":
        return GENERATOR
    if status == "retrieve_more":
        return QUERY_REWRITER
    raise ValueError(f"unknown verification status: {status}")


def next_agent(last_agent: str, state: AgentState) -> str:
    """Dispatch to the transition for the last completed agent."""
    transitions = {
        ROUTER: next_after_router,
        PLANNER: next_after_planner,
        QUERY_REWRITER: next_after_rewriter,
        RETRIEVER: next_after_retriever,
        RERANKER: next_after_reranker,
        GRADER: next_after_grader,
        GENERATOR: next_after_generator,
        VERIFIER: next_after_verifier,
    }
    try:
        return transitions[last_agent](state)
    except KeyError as error:
        raise ValueError(f"unknown agent: {last_agent}") from error
