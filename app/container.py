"""Defines application dependency wiring."""

from app import stubs
from config.settings import Settings
from core.base_agent import BaseAgent
from orchestration.retry_policy import RetryPolicy
from orchestration.supervisor import Supervisor


def build_supervisor(settings: Settings | None = None, agents: dict[str, BaseAgent] | None = None) -> Supervisor:
    """Build a Supervisor from settings and registered agents."""
    configured_settings = settings if settings is not None else Settings()
    # Real agents will be registered here after their implementations merge.
    configured_agents = agents if agents is not None else {
        "router": stubs.Router(),
        "planner": stubs.Planner(),
        "query_rewriter": stubs.QueryRewriter(),
        "retriever": stubs.Retriever(),
        "reranker": stubs.Reranker(),
        "grader": stubs.Grader(),
        "generator": stubs.Generator(),
        "verifier": stubs.Verifier(),
    }
    policy = RetryPolicy(
        max_retrieval_rounds=configured_settings.max_retrieval_rounds,
        max_verification_revisions=configured_settings.max_verification_revisions,
        max_agent_retries=configured_settings.max_agent_retries,
        max_total_steps=configured_settings.max_total_steps,
    )
    return Supervisor(configured_agents, policy)
