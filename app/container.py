"""Defines application dependency wiring."""

from app import stubs
from app.llm_factory import make_llm_client
from agents.grader import GraderAgent
from agents.generator import GeneratorAgent
from agents.nli_verifier import ModernBertNLISupport
from agents.planner import PlannerAgent
from agents.query_rewriter import QueryRewriterAgent
from agents.retriever import RetrieverAgent
from agents.reranker import RerankerAgent
from agents.router import RouterAgent
from agents.verifier import VerifierAgent
from app.services import KnowledgeBaseService
from config.settings import Settings
from core.base_agent import BaseAgent
from llm.client import GeminiClientProtocol
from orchestration.retry_policy import RetryPolicy
from orchestration.supervisor import Supervisor


def build_supervisor(
    settings: Settings | None = None,
    agents: dict[str, BaseAgent] | None = None,
    knowledge_base: KnowledgeBaseService | None = None,
    llm: GeminiClientProtocol | None = None,
) -> Supervisor:
    """Build a Supervisor from settings and registered agents."""
    configured_settings = settings if settings is not None else Settings()
    if agents is None:
        configured_llm = llm if llm is not None else make_llm_client(configured_settings)
        configured_knowledge_base = knowledge_base or KnowledgeBaseService(settings=configured_settings)
        configured_agents: dict[str, BaseAgent] = {
            "router": stubs.Router(),
            "planner": stubs.Planner(),
            "query_rewriter": stubs.QueryRewriter(),
            "retriever": RetrieverAgent(
                index=configured_knowledge_base,
                top_k=configured_settings.top_k,
                mode=configured_settings.retrieval_mode,
            ),
            "reranker": stubs.Reranker(),
            "grader": stubs.Grader(),
            "generator": stubs.Generator(),
            "verifier": stubs.Verifier(),
        }
        configured_agents.update({
            "planner": PlannerAgent(),
            "query_rewriter": QueryRewriterAgent(),
        })
        if configured_llm is not None:
            semantic_support = None
            if configured_settings.nli_verifier_enabled:
                semantic_support = ModernBertNLISupport(
                    configured_settings.nli_model_name,
                    confidence_threshold=configured_settings.nli_confidence_threshold,
                )
            configured_agents.update({
                "router": RouterAgent(
                    configured_llm,
                    document_names_provider=configured_knowledge_base.document_names,
                ),
                "planner": PlannerAgent(configured_llm),
                "query_rewriter": QueryRewriterAgent(configured_llm),
                "reranker": RerankerAgent(top_k=configured_settings.top_k, llm=configured_llm),
                "grader": GraderAgent(configured_llm),
                "generator": GeneratorAgent(configured_llm),
                "verifier": VerifierAgent(
                    configured_llm,
                    nli_support=semantic_support,
                    nli_action=configured_settings.nli_verifier_action,
                ),
            })
        # Plug in RerankerAgent when its implementation is available on this branch.
    else:
        configured_agents = agents
    policy = RetryPolicy(
        max_retrieval_rounds=configured_settings.max_retrieval_rounds,
        max_verification_revisions=configured_settings.max_verification_revisions,
        max_agent_retries=configured_settings.max_agent_retries,
        max_total_steps=configured_settings.max_total_steps,
    )
    return Supervisor(configured_agents, policy)
