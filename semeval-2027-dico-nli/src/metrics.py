"""Thin wrapper around the official DiCo-NLI evaluation functions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from evaluation_functions.io import read_reference_file
from evaluation_functions.metrics import compute_evaluation
from evaluation_functions.validation import validate_reference_records


def load_gold_records(path: str | Path):
    """Load and validate an official reference CSV."""
    return validate_reference_records(read_reference_file(path))


def evaluate_predictions(
    gold_by_id: Mapping[str, object],
    instance_ids: Iterable[str],
    predicted_labels: Iterable[str],
) -> dict:
    """Compute the official Weighted F1 / SoftCons / HardCons report.

    ``instance_ids`` selects the evaluated subset (e.g. the internal validation
    rows) from a larger reference mapping.  The subset must contain complete
    reversible pairs, which the grouped split guarantees.
    """
    ids = list(instance_ids)
    preds = list(predicted_labels)
    if len(ids) != len(preds):
        raise ValueError("instance_ids and predicted_labels must have equal length")

    gold_subset = {instance_id: gold_by_id[instance_id] for instance_id in ids}
    prediction_map = dict(zip(ids, preds))
    return compute_evaluation(gold_subset, prediction_map).to_dict()


def flatten_report(report: dict) -> dict:
    """Flatten the key metrics for compact CSV histories."""
    classification = report["classification"]
    consistency = report["consistency"]
    return {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "macro_f1": classification["macro_f1"],
        "accuracy": classification["accuracy"],
        "total_instances": classification["total_instances"],
        "reversible_pairs": consistency["reversible_pairs"],
        "soft_consistent_pairs": consistency["soft_consistent_pairs"],
        "hard_correct_pairs": consistency["hard_correct_pairs"],
    }
