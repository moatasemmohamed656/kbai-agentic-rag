"""Unit tests for RetrieverAgent."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.retriever import RetrieverAgent
from core.errors import RetrievalError, ValidationError
from core.state import AgentState, EvidenceChunk
from rag.embeddings import CallableEmbedder
from rag.indexing import IndexingPipeline


def _keyword_embedder() -> CallableEmbedder:
    vocab = ("thesis", "deadline", "defense", "parking")

    def encode(texts):
        return [
            [float(text.casefold().count(w)) for w in vocab]
            for text in texts
        ]

    return CallableEmbedder(encode, model_name="test-4d")


def _build_test_index(tmp_path: Path) -> IndexingPipeline:
    pipeline = IndexingPipeline(
        storage_dir=tmp_path / "store",
        embedder=_keyword_embedder(),
        chunk_size=200,
        chunk_overlap=20,
    )
    pipeline.index_bytes(
        b"Master thesis submission deadline is May 15.", "thesis_rules.txt"
    )
    pipeline.index_bytes(
        b"Thesis defense requires a three-member faculty committee.", "defense_rules.txt"
    )
    pipeline.index_bytes(
        b"Campus parking permits are issued at Gate 1.", "parking.txt"
    )
    return pipeline


def test_retriever_executes_pending_queries_and_does_not_mutate_state(tmp_path: Path):
    index = _build_test_index(tmp_path)
    agent = RetrieverAgent(index=index, top_k=2, mode="hybrid")

    state = AgentState(
        session_id="s1",
        question="What about its deadline?",
        resolved_question="What is the master thesis deadline?",
        pending_queries=["thesis deadline", "defense committee"],
        executed_queries=["prior query"],
        retrieval_attempts=1,
    )

    result = agent.execute(state)
    assert result.ok

    # Input state must not be mutated directly.
    assert state.candidates == []
    assert state.pending_queries == ["thesis deadline", "defense committee"]
    assert state.executed_queries == ["prior query"]
    assert state.retrieval_attempts == 1

    # Output moves pending_queries -> executed_queries and increments attempts.
    assert result.output["pending_queries"] == []
    assert result.output["executed_queries"] == [
        "prior query",
        "thesis deadline",
        "defense committee",
    ]
    assert result.output["retrieval_attempts"] == 2
    assert "evidence found" in result.decision_summary

    candidates = result.output["candidates"]
    assert len(candidates) >= 2
    assert all(isinstance(c, EvidenceChunk) for c in candidates)
    assert len({c.chunk_id for c in candidates}) == len(candidates)
    doc_names = {c.doc_name for c in candidates}
    assert "thesis_rules.txt" in doc_names
    assert "defense_rules.txt" in doc_names


def test_retriever_falls_back_to_subquestions_or_question_and_merges_retries(tmp_path: Path):
    index = _build_test_index(tmp_path)
    agent = RetrieverAgent(index=index, top_k=1, mode="keyword")

    # Round 1: no pending_queries -> uses question.
    state = AgentState(session_id="s2", question="thesis deadline")
    r1 = agent.execute(state)
    assert r1.ok
    state.merge(r1.output)
    assert len(state.candidates) == 1
    assert state.candidates[0].doc_name == "thesis_rules.txt"

    # Round 2: Rewriter provides a new pending query for missing info -> merges without losing round 1.
    state.pending_queries = ["faculty committee defense"]
    r2 = agent.execute(state)
    assert r2.ok
    state.merge(r2.output)
    assert state.retrieval_attempts == 2
    assert {c.doc_name for c in state.candidates} == {
        "thesis_rules.txt",
        "defense_rules.txt",
    }


def test_retriever_reports_no_evidence_when_nothing_matches(tmp_path: Path):
    index = _build_test_index(tmp_path)
    agent = RetrieverAgent(index=index, top_k=3, mode="keyword")

    state = AgentState(session_id="s3", question="quantum entanglement protocol")
    result = agent.execute(state)

    assert result.ok
    assert result.output["candidates"] == []
    assert result.output["retrieval_attempts"] == 1
    assert "no evidence" in result.decision_summary


def test_retriever_accepts_custom_search_callable_and_validates_config():
    def fake_tool(**kwargs):
        return [
            {
                "chunk_id": "c-1",
                "doc_id": "d-1",
                "doc_name": "manual.pdf",
                "page": 3,
                "text": "Reset button is on the back panel.",
                "score": 0.92,
            }
        ]

    agent = RetrieverAgent(search_fn=fake_tool, top_k=3, mode="semantic")
    result = agent.execute(AgentState(session_id="s4", question="reset button"))
    assert result.ok
    assert result.output["candidates"][0].page == 3
    assert result.output["candidates"][0].doc_name == "manual.pdf"

    # Misconfigured agent returns an error through BaseAgent.execute().
    unconfigured = RetrieverAgent()
    err_result = unconfigured.execute(AgentState(session_id="s5", question="anything"))
    assert not err_result.ok
    assert "no index or search_fn" in (err_result.error or "").lower()

    with pytest.raises(ValidationError):
        RetrieverAgent(search_fn=fake_tool, top_k=0)
    with pytest.raises(ValidationError):
        RetrieverAgent(search_fn=fake_tool, mode="invalid_mode")
    with pytest.raises(RetrievalError):
        RetrieverAgent(search_fn=fake_tool, max_candidates=0)
