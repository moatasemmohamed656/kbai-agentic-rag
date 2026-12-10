"""Evaluate the NLI support model on the project's own evaluation corpus.

The script builds claim-evidence cases from ``evaluation/datasets/questions.json``
and the fictional policy documents in ``data/documents``:

- **positive**: the expected answer paired with its expected document;
- **negative (unrelated)**: the expected answer paired with an unrelated document;
- **negative (perturbed)**: the expected answer with altered numbers or month
  names paired with its expected document.

Every case is scored by ``ModernBertNLISupport``; a positive case is correct when
the evidence entails the claim (``EQUIVALENCE`` or ``FORWARD_ENTAILMENT``), and a
negative case is correct when it does not. The per-case records and the summary
are written to ``data/eval/nli_support_report.json``.

Run from the repository root::

    python -m evaluation.nli_support_eval --model sayfeldinn/modernbert-base-dico-nli-optimized
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from agents.nli_verifier import ModernBertNLISupport
from core.state import EvidenceChunk
from rag.ingestion.chunker import chunk_document
from rag.ingestion.loaders import load_document

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "datasets" / "questions.json"
DOCUMENTS_PATH = ROOT / "data" / "documents"
DEFAULT_OUTPUT = ROOT / "data" / "eval" / "nli_support_report.json"
DEFAULT_MODEL = "sayfeldinn/modernbert-base-dico-nli-optimized"

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+")
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _tokens(text: str) -> set[str]:
    """Tokenize text into lowercased word tokens for overlap scoring."""
    return {token for token in _WORD.findall(text.casefold()) if len(token) > 2}


def _load_document_chunks(documents_dir: Path) -> dict[str, list[EvidenceChunk]]:
    """Load and chunk every policy TXT file into evidence chunks."""
    documents: dict[str, list[EvidenceChunk]] = {}
    for path in sorted(documents_dir.glob("*.txt")):
        loaded = load_document(path)
        chunks = chunk_document(loaded)
        documents[path.name] = [
            EvidenceChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page=chunk.page,
                text=chunk.text,
                score=0.0,
            )
            for chunk in chunks
        ]
    return documents


def _best_chunk(answer: str, chunks: list[EvidenceChunk]) -> EvidenceChunk:
    """Select the chunk with the highest token overlap with the answer."""
    answer_tokens = _tokens(answer)
    return max(chunks, key=lambda chunk: len(answer_tokens & _tokens(chunk.text)))


def _perturb(answer: str) -> tuple[str, bool]:
    """Change one concrete value in an answer so the evidence no longer supports it."""
    if _NUMBER.search(answer):
        return _NUMBER.sub(lambda match: str(int(match.group()) + 7), answer), True
    for month in _MONTHS:
        if month in answer:
            replacement = _MONTHS[(_MONTHS.index(month) + 4) % 12]
            return answer.replace(month, replacement), True
    return answer, False


def build_cases(
    dataset_path: Path = DATASET_PATH,
    documents_dir: Path = DOCUMENTS_PATH,
) -> list[dict[str, Any]]:
    """Build positive and negative claim-evidence cases from the question set."""
    questions = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = _load_document_chunks(documents_dir)
    if not documents:
        raise FileNotFoundError(f"No TXT documents found in {documents_dir}.")
    rng = random.Random(42)
    cases: list[dict[str, Any]] = []
    for question in questions:
        expected = str(question.get("expected_answer", "")).strip()
        if not expected or question.get("category") == "unanswerable":
            continue
        expected_names = [name for name in question.get("expected_docs", []) if name in documents]
        if not expected_names:
            continue
        source_chunks = [chunk for name in expected_names for chunk in documents[name]]
        support_chunk = _best_chunk(expected, source_chunks)
        cases.append(
            {"question_id": question["id"], "kind": "positive", "answer": expected, "chunk": support_chunk}
        )
        other_names = [name for name in documents if name not in expected_names]
        unrelated = rng.choice(documents[rng.choice(other_names)])
        cases.append(
            {"question_id": question["id"], "kind": "negative_unrelated", "answer": expected, "chunk": unrelated}
        )
        perturbed, changed = _perturb(expected)
        if changed:
            cases.append(
                {"question_id": question["id"], "kind": "negative_perturbed", "answer": perturbed, "chunk": support_chunk}
            )
    return cases


def evaluate(cases: list[dict[str, Any]], support: ModernBertNLISupport) -> dict[str, Any]:
    """Run the support model over all cases and aggregate accuracy statistics."""
    records: list[dict[str, Any]] = []
    for case in cases:
        chunk = case["chunk"]
        report = support.check_claims(case["answer"], [chunk], [chunk.chunk_id])
        best = max(report.checks, key=lambda check: check.confidence) if report.checks else None
        label = best.label if best is not None else "N/A"
        confidence = best.confidence if best is not None else 0.0
        positive = case["kind"] == "positive"
        records.append(
            {
                "question_id": case["question_id"],
                "kind": case["kind"],
                "answer": case["answer"],
                "chunk_id": chunk.chunk_id,
                "doc_name": chunk.doc_name,
                "label": label,
                "confidence": round(confidence, 4),
                "status": report.status,
                "accepts": report.status == "pass",
                "correct": (report.status == "pass") == positive,
            }
        )
    positives = [record for record in records if record["kind"] == "positive"]
    negatives = [record for record in records if record["kind"] != "positive"]
    summary = {
        "model": support.model_name,
        "confidence_threshold": support.confidence_threshold,
        "cases": len(records),
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "positive_support_rate": round(sum(record["accepts"] for record in positives) / max(1, len(positives)), 4),
        "negative_rejection_rate": round(sum(not record["accepts"] for record in negatives) / max(1, len(negatives)), 4),
        "accuracy": round(sum(record["correct"] for record in records) / max(1, len(records)), 4),
        "labels": {
            label: sum(1 for record in records if record["label"] == label)
            for label in sorted({record["label"] for record in records})
        },
    }
    return {"summary": summary, "records": records}


def main() -> None:
    """Parse arguments, run the evaluation, and write the JSON report."""
    parser = argparse.ArgumentParser(description="Evaluate the NLI support model on the RAG evaluation corpus.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id or local model directory.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination JSON report path.")
    parser.add_argument("--threshold", type=float, default=0.55, help="Confidence threshold for support decisions.")
    args = parser.parse_args()

    support = ModernBertNLISupport(args.model, confidence_threshold=args.threshold)
    cases = build_cases()
    payload = evaluate(cases, support)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = payload["summary"]
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
