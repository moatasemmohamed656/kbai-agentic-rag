"""Build sentence-level support-check training data from the policy corpus.

The fine-tuned verifier model needs sentence-level claim-evidence pairs, while
the original DiCo-NLI checkpoint was trained on short phrases. This script
derives domain pairs from the fictional policy documents in ``data/documents``:

- **equivalence**: a sentence against itself, emitted as a reciprocal pair;
- **forward / backward**: a sentence against a shortened version of it (the
  shortened claim is entailed by the full sentence, not the other way round);
- **negative (sibling)**: a sentence against another sentence from the same
  document;
- **negative (cross-document)**: a sentence against a sentence from another
  document;
- **negative (value swap)**: a sentence against a version of itself with altered
  numbers, times or month names.

The split is by document, so no validation document contributes training pairs.
Outputs are written under ``--output-dir`` (default ``nli_support/data``) as
``train.csv``, ``dev.csv`` (both usable as training CSV and as reference CSV)
and ``summary.json``.

Run from the repository root::

    python nli_support/build_support_data.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.nli_verifier import split_sentences  # noqa: E402

DEFAULT_DOCUMENTS = ROOT / "data" / "documents"
DEFAULT_OUTPUT = ROOT / "nli_support" / "data"
VALIDATION_DOCUMENTS = 4
SEED = 42

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TIME = re.compile(r"\d{1,2}:\d{2}")
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_NEGATIONS = {"not", "no", "never", "only", "unless", "without", "cannot", "may"}
_TRAILING_PHRASE = re.compile(
    r"\s(?:in|on|at|by|for|with|from|within|during|after|before|under|through|to)\s[^,;.]*[.!?]?$",
    re.IGNORECASE,
)
_LEADING_PHRASE = re.compile(r"^(?:At|On|In|By|After|Before|During|Under|Within)\s[^,]+,\s*(.+)$")


def _tokens(text: str) -> set[str]:
    """Tokenize text into lowercased content tokens."""
    return {token for token in _WORD.findall(text.casefold()) if len(token) > 2}


def _has_negation(text: str) -> bool:
    """Return whether dropped text carries a negation or a modal qualifier."""
    return bool(_tokens(text) & _NEGATIONS)


def load_document_sentences(documents_dir: Path) -> dict[str, list[str]]:
    """Read every policy document and split it into usable sentences."""
    documents: dict[str, list[str]] = {}
    for path in sorted(documents_dir.glob("*.txt")):
        sentences = [sentence for sentence in split_sentences(path.read_text(encoding="utf-8")) if len(sentence.split()) >= 5]
        if sentences:
            documents[path.name] = sentences
    return documents


def shorten(sentence: str) -> list[str]:
    """Drop clauses or phrases so the full sentence still entails each result."""
    candidates: list[str] = []
    if ";" in sentence:
        head = sentence.split(";")[0].strip()
        if len(head.split()) >= 5:
            candidates.append(head if head.endswith(".") else head + ".")
    head, separator, tail = sentence.rpartition(",")
    if separator and len(head.split()) >= 5 and len(tail.split()) >= 4 and not _has_negation(tail):
        candidates.append(head.strip() + ".")
    match = _TRAILING_PHRASE.search(sentence)
    if match and len(sentence[: match.start()].split()) >= 5 and not _has_negation(match.group(0)):
        candidates.append(sentence[: match.start()].strip() + ".")
    match = _LEADING_PHRASE.match(sentence)
    if match and len(match.group(1).split()) >= 5:
        candidates.append(match.group(1).strip())
    valid: list[str] = []
    for candidate in candidates:
        if not _tokens(candidate) or len(candidate) >= len(sentence) - 5 or candidate in valid:
            continue
        valid.append(candidate)
    valid.sort(key=len, reverse=True)
    return valid[:2]


def swap_values(sentence: str) -> str | None:
    """Change one concrete value so the claim is no longer supported by the evidence."""
    if _TIME.search(sentence):
        return _TIME.sub(lambda match: "10:15", sentence)
    if _NUMBER.search(sentence):
        return _NUMBER.sub(lambda match: str(int(float(match.group()) + 7)), sentence)
    for month in _MONTHS:
        if month in sentence:
            replacement = _MONTHS[(_MONTHS.index(month) + 4) % 12]
            return sentence.replace(month, replacement)
    return None


def build_split(documents: dict[str, list[str]]) -> dict[str, Any]:
    """Create reciprocal and singleton rows for every sentence of the documents."""
    rows: list[dict[str, str]] = []
    counter = 0
    other_sentences = [(name, sentence) for name, sentences in documents.items() for sentence in sentences]

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"sup-{counter:06d}"

    def add_pair(first_text: str, second_text: str, first_label: str, second_label: str) -> None:
        first_id, second_id = next_id(), next_id()
        pair_id = f"pair-{counter // 2:06d}"
        rows.append({"instance_id": first_id, "pair_id": pair_id, "reverse_pair_id": second_id, "text1": first_text, "text2": second_text, "label": first_label})
        rows.append({"instance_id": second_id, "pair_id": pair_id, "reverse_pair_id": first_id, "text1": second_text, "text2": first_text, "label": second_label})

    def add_negative(document: str, sentence: str, candidate: str) -> None:
        rows.append(
            {
                "instance_id": next_id(),
                "pair_id": f"pair-{counter:06d}",
                "reverse_pair_id": "",
                "text1": sentence,
                "text2": candidate,
                "label": "NEGATIVE_OTHER",
            }
        )

    rng = random.Random(SEED)
    for name, sentences in documents.items():
        for sentence in sentences:
            add_pair(sentence, sentence, "EQUIVALENCE", "EQUIVALENCE")
            for shortened in shorten(sentence):
                add_pair(sentence, shortened, "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT")
            siblings = [candidate for candidate in sentences if candidate != sentence]
            if siblings:
                sibling = rng.choice(siblings)
                if len(_tokens(sibling) & _tokens(sentence)) / max(1, len(_tokens(sibling) | _tokens(sentence))) < 0.6:
                    add_negative(name, sentence, sibling)
            outside = [candidate for document, candidate in other_sentences if document != name]
            if outside and rng.random() < 0.6:
                add_negative(name, sentence, rng.choice(outside))
            swapped = swap_values(sentence)
            if swapped is not None and swapped != sentence:
                add_negative(name, sentence, swapped)
    return {"rows": rows}


def main() -> None:
    """Build the document-level split and write CSVs plus a summary."""
    parser = argparse.ArgumentParser(description="Build sentence-level support-check training data.")
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    documents = load_document_sentences(args.documents)
    if len(documents) <= VALIDATION_DOCUMENTS:
        raise ValueError("Not enough documents to build a train/validation split.")
    names = sorted(documents)
    rng = random.Random(SEED)
    shuffled = names[:]
    rng.shuffle(shuffled)
    validation_names = set(shuffled[:VALIDATION_DOCUMENTS])
    train_documents = {name: sentences for name, sentences in documents.items() if name not in validation_names}
    dev_documents = {name: sentences for name, sentences in documents.items() if name in validation_names}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"seed": SEED, "validation_documents": sorted(validation_names)}
    for split_name, split_documents in (("train", train_documents), ("dev", dev_documents)):
        payload = build_split(split_documents)
        rows = payload["rows"]
        destination = args.output_dir / f"{split_name}.csv"
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["instance_id", "pair_id", "reverse_pair_id", "text1", "text2", "label"])
            for row in rows:
                writer.writerow([row["instance_id"], row["pair_id"], row["reverse_pair_id"], row["text1"], row["text2"], row["label"]])
        labels: dict[str, int] = {}
        for row in rows:
            labels[row["label"]] = labels.get(row["label"], 0) + 1
        summary[split_name] = {
            "documents": sorted(split_documents),
            "sentences": sum(len(sentences) for sentences in split_documents.values()),
            "rows": len(rows),
            "labels": labels,
        }
        print(f"{destination}: {len(rows)} rows {labels}")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Validation documents: {', '.join(sorted(validation_names))}")


if __name__ == "__main__":
    main()
