"""Unit and integration tests for RAG ingestion, storage, indexing, and retrieval."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from core.errors import RetrievalError, ValidationError
from rag.embeddings import CallableEmbedder, SentenceTransformerEmbedder
from rag.indexing import IndexingPipeline
from rag.ingestion.chunker import DocumentChunk, chunk_document, chunk_text, validate_chunk_params
from rag.ingestion.loaders import load_bytes, load_document
from rag.ingestion.normalizer import is_effectively_empty, normalize_whitespace
from rag.retrieval.fusion import (
    fuse_results,
    min_max_normalize,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from rag.retrieval.lexical import BM25Retriever, TFIDFRetriever, tokenize
from rag.retrieval.similarity import batch_cosine_similarity, cosine_similarity, semantic_search
from rag.storage import LocalVectorStore


def _keyword_embedder() -> CallableEmbedder:
    """Deterministic 4D topic embedder for unit tests (no model download required)."""
    vocab = ("thesis", "deadline", "parking", "defense")

    def encode(texts):
        vectors = []
        for text in texts:
            lower = text.casefold()
            vec = [float(lower.count(word)) for word in vocab]
            vectors.append(vec)
        return vectors

    return CallableEmbedder(encode, model_name="test-keyword-4d")


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using reportlab."""
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for page_text in pages:
        pdf.drawString(72, 720, page_text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


# ---- Normalization & Ingestion ----

def test_normalize_whitespace_cleans_spaces_and_newlines():
    raw = "  Hello\x00   world \r\n\r\n\r\n  Line\t\t two  "
    assert normalize_whitespace(raw) == "Hello world\n\nLine two"
    assert normalize_whitespace(raw, preserve_paragraphs=False) == "Hello world Line two"
    assert is_effectively_empty("   \n\t ")


def test_load_txt_document_and_chunk_metadata(tmp_path: Path):
    txt_file = tmp_path / "regulations.txt"
    txt_file.write_text("Alpha beta gamma. " * 25, encoding="utf-8")

    doc = load_document(txt_file)
    assert doc.file_type == "txt"
    assert doc.pages[0].page_number is None

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.doc_id == doc.doc_id for c in chunks)
    assert all(c.doc_name == "regulations.txt" for c in chunks)
    assert all(c.page is None for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_load_pdf_preserves_page_numbers_and_chunks():
    pdf_bytes = _make_pdf_bytes([
        "Master thesis deadline is May 15 for spring semester.",
        "Thesis defense requires three committee members.",
    ])
    doc = load_bytes(pdf_bytes, "handbook.pdf")
    assert doc.file_type == "pdf"
    assert [p.page_number for p in doc.pages] == [1, 2]

    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20)
    assert [c.page for c in chunks] == [1, 2]
    assert "May 15" in chunks[0].text
    assert "committee" in chunks[1].text


@pytest.mark.parametrize(
    "filename, payload",
    [
        ("empty.txt", b""),
        ("whitespace.txt", b"   \n\t  "),
        ("binary.txt", b"abc\x00def"),
        ("notes.docx", b"not supported"),
        ("corrupt.pdf", b"not actually a pdf"),
    ],
)
def test_invalid_or_empty_files_raise_retrieval_error(filename: str, payload: bytes):
    with pytest.raises(RetrievalError):
        load_bytes(payload, filename)


def test_chunk_param_validation_and_overlap():
    with pytest.raises(ValidationError):
        validate_chunk_params(0, 0)
    with pytest.raises(ValidationError):
        validate_chunk_params(100, -1)
    with pytest.raises(ValidationError):
        validate_chunk_params(100, 100)

    windows = chunk_text("word " * 60, chunk_size=80, chunk_overlap=20)
    assert len(windows) >= 3
    # Adjacent chunks share overlapping text.
    first_tail = windows[0][0][-10:]
    assert first_tail.strip() in windows[1][0]


# ---- Similarity, Lexical Search, and Hybrid Fusion ----

def test_cosine_similarity_handles_zero_and_empty_vectors():
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    with pytest.raises(ValidationError):
        cosine_similarity([1.0, 2.0], [1.0])

    matrix = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = batch_cosine_similarity([1.0, 0.0], matrix)
    assert list(scores) == [1.0, 0.0, 0.0]
    assert list(batch_cosine_similarity([0.0, 0.0], matrix)) == [0.0, 0.0, 0.0]
    assert list(batch_cosine_similarity([1.0, 0.0], np.empty((0, 0)))) == []


def test_semantic_and_lexical_search_handle_empty_and_rank_correctly():
    chunks = [
        DocumentChunk("c1", "d1", "doc1.txt", 1, 0, "Thesis deadline is May 15", 0, 25),
        DocumentChunk("c2", "d1", "doc1.txt", 2, 1, "Campus parking permit office", 0, 28),
        DocumentChunk("c3", "d2", "doc2.txt", None, 0, "التقديم على رسالة الماجستير", 0, 27),
    ]
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.2, 0.0]], dtype=np.float32)

    sem_top = semantic_search([1.0, 0.0], chunks, matrix, top_k=2)
    assert [c.chunk_id for c, _ in sem_top] == ["c1", "c3"]
    assert semantic_search([], chunks, matrix, top_k=2) == []

    bm25 = BM25Retriever(chunks)
    assert bm25.search("", top_k=2) == []
    assert bm25.search("unmatchedtokenxyz", top_k=2) == []
    bm25_hits = bm25.search("thesis deadline", top_k=2)
    assert bm25_hits[0][0].chunk_id == "c1"
    # Unicode / Arabic tokenization works too.
    assert "رسالة" in tokenize(chunks[2].text)
    assert bm25.search("رسالة الماجستير", top_k=1)[0][0].chunk_id == "c3"

    tfidf = TFIDFRetriever(chunks)
    assert tfidf.search("parking permit", top_k=1)[0][0].chunk_id == "c2"


def test_hybrid_fusion_normalization_and_modes():
    assert min_max_normalize({}) == {}
    assert min_max_normalize({"a": 5.0, "b": 5.0}) == {"a": 1.0, "b": 1.0}
    assert min_max_normalize({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}

    c1 = DocumentChunk("c1", "d1", "a.txt", 1, 0, "first", 0, 5)
    c2 = DocumentChunk("c2", "d1", "a.txt", 1, 1, "second", 0, 6)
    c3 = DocumentChunk("c3", "d1", "a.txt", 1, 2, "third", 0, 5)

    sem = [(c1, 0.9), (c2, 0.5)]
    kw = [(c2, 8.0), (c3, 4.0)]

    weighted = weighted_score_fusion(sem, kw, alpha=0.5, top_k=3)
    assert len(weighted) == 3
    assert {c.chunk_id for c, _ in weighted} == {"c1", "c2", "c3"}

    rrf = reciprocal_rank_fusion([sem, kw], k=60, top_k=2)
    assert rrf[0][0].chunk_id == "c2"  # present in both lists at high rank

    assert [c.chunk_id for c, _ in fuse_results(sem, kw, mode="semantic", top_k=1)] == ["c1"]
    assert [c.chunk_id for c, _ in fuse_results(sem, kw, mode="keyword", top_k=1)] == ["c2"]


# ---- Storage & IndexingPipeline ----

def test_storage_save_reload_remove_and_rebuild(tmp_path: Path):
    storage_dir = tmp_path / "index_store"
    doc1 = tmp_path / "thesis.txt"
    doc2 = tmp_path / "parking.txt"
    doc1.write_text("Thesis deadline is May 15. Defense follows in June. " * 4, encoding="utf-8")
    doc2.write_text("Parking permit registration opens at the main campus gate.", encoding="utf-8")

    pipeline = IndexingPipeline(
        storage_dir=storage_dir,
        embedder=_keyword_embedder(),
        chunk_size=120,
        chunk_overlap=20,
    )
    rec1 = pipeline.index_file(doc1, auto_save=True)
    rec2 = pipeline.index_file(doc2, auto_save=True)

    assert pipeline.store.num_documents == 2
    assert pipeline.store.num_chunks >= 2

    # Save & reload round-trip.
    reloaded = IndexingPipeline.load(storage_dir, embedder=_keyword_embedder())
    assert reloaded.store.num_documents == 2
    assert reloaded.store.num_chunks == pipeline.store.num_chunks

    hits = reloaded.search("thesis deadline", top_k=2, mode="hybrid")
    assert hits and hits[0].doc_name == "thesis.txt"

    # Remove document deletes all its chunks and vectors.
    removed_count = reloaded.remove_document(rec1.doc_id, auto_save=True)
    assert removed_count == rec1.chunk_count
    assert reloaded.store.num_documents == 1
    assert all(c.doc_id == rec2.doc_id for c in reloaded.store.chunks)

    # Rebuild with new chunking settings updates stored chunks.
    rebuilt = reloaded.rebuild(chunk_size=40, chunk_overlap=10, auto_save=True)
    assert len(rebuilt) == 1
    assert reloaded.store.chunk_size == 40
    assert reloaded.store.num_chunks >= 2

    # Verify reload after removal & rebuild stays consistent.
    reloaded_again = IndexingPipeline.load(storage_dir, embedder=_keyword_embedder())
    assert reloaded_again.store.num_documents == 1
    assert reloaded_again.store.num_chunks == reloaded.store.num_chunks


def test_index_bytes_supports_rebuild_and_records_failures(tmp_path: Path):
    pipeline = IndexingPipeline(
        storage_dir=tmp_path / "kb",
        embedder=_keyword_embedder(),
        chunk_size=80,
        chunk_overlap=10,
    )
    rec = pipeline.index_bytes(b"Thesis defense requirements and committee approval.", "rules.txt")
    assert rec.status == "indexed"

    with pytest.raises(RetrievalError):
        pipeline.index_bytes(b"", "empty.txt")

    docs = pipeline.list_documents()
    statuses = {d.doc_name: d.status for d in docs}
    assert statuses["rules.txt"] == "indexed"
    assert statuses["empty.txt"] == "error"

    rebuilt = pipeline.rebuild(chunk_size=30, chunk_overlap=5)
    assert len(rebuilt) == 1
    assert pipeline.store.num_chunks >= 2


def test_pretrained_sentence_transformer_embedder_local_smoke(tmp_path: Path):
    """Smoke-test with the locally cached SentenceTransformer model if available."""
    embedder = SentenceTransformerEmbedder(local_files_only=True)
    try:
        vecs = embedder.embed_texts(["Graduate thesis deadline"])
    except RetrievalError:
        pytest.skip("Local HuggingFace embedding model not cached in this environment.")

    assert len(vecs) == 1
    assert len(vecs[0]) > 0
