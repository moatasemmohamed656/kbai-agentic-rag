"""Integration tests for persistent knowledge-base upload and retrieval."""

from pathlib import Path
from collections.abc import Sequence

from agents.retriever import RetrieverAgent
from config.settings import Settings, load_settings
from core.state import AgentState, EvidenceChunk
from rag.embeddings import CallableEmbedder
from app.services import KnowledgeBaseService


def _test_embedder() -> CallableEmbedder:
    """Create a deterministic embedder without downloading a model."""
    def encode(texts: Sequence[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    return CallableEmbedder(encode, model_name="test-callable-embedder")


def _retrieve(service: KnowledgeBaseService, settings: Settings) -> list[EvidenceChunk]:
    """Run the production RetrieverAgent against the knowledge-base adapter."""
    agent = RetrieverAgent(
        index=service,
        top_k=settings.top_k,
        mode=settings.retrieval_mode,
    )
    result = agent.execute(
        AgentState(session_id="test", question="cobalt lantern policy phrase")
    )
    assert result.ok, result.error
    return result.output["candidates"]


def test_upload_rebuild_retrieve_remove_and_reload(tmp_path: Path) -> None:
    """Persist document chunks, preserve citation metadata, and remove them cleanly."""
    storage_dir = tmp_path / "knowledge_base"
    settings = load_settings(
        {
            "chunk_size": 60,
            "chunk_overlap": 10,
            "top_k": 5,
            "retrieval_mode": "keyword",
        }
    )
    filename = "policy-notes.txt"
    content = (
        "The cobalt lantern policy phrase marks the archive deadline. " * 8
    ).encode("utf-8")
    embedder = _test_embedder()
    knowledge_base = KnowledgeBaseService(
        settings=settings,
        storage_dir=storage_dir,
        embedder=embedder,
    )

    uploaded = knowledge_base.add_document(filename, content)
    assert uploaded["status"] == "indexed"
    assert uploaded["size_bytes"] == len(content)
    rebuilt = knowledge_base.rebuild_index(settings)
    assert rebuilt["documents"] == 1
    assert rebuilt["chunks"] > 1

    retrieved = _retrieve(knowledge_base, settings)
    assert retrieved
    citation_ids = [chunk.chunk_id for chunk in retrieved]
    citation_lookup = {chunk.chunk_id: chunk for chunk in retrieved}
    assert citation_lookup[citation_ids[0]].doc_name == filename
    assert citation_lookup[citation_ids[0]].doc_id == uploaded["doc_id"]
    assert citation_lookup[citation_ids[0]].page is None

    reloaded = KnowledgeBaseService(
        settings=settings,
        storage_dir=storage_dir,
        embedder=_test_embedder(),
    )
    persisted_results = _retrieve(reloaded, settings)
    assert [chunk.chunk_id for chunk in persisted_results] == citation_ids
    assert all(chunk.doc_name == filename for chunk in persisted_results)

    reloaded.remove_document(filename)
    assert reloaded.counts() == {"documents": 0, "chunks": 0}
    assert _retrieve(reloaded, settings) == []

    after_removal_reload = KnowledgeBaseService(
        settings=settings,
        storage_dir=storage_dir,
        embedder=_test_embedder(),
    )
    assert _retrieve(after_removal_reload, settings) == []
