"""Build error-analysis tables and a qualitative report for the dev set.

The analysis joins predictions back to identifiers *after* inference only.
No identifier, pair id or reverse-pair id is ever used as a model feature.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .common import DEV_REFERENCE, FIGURES, LABELS, RESULTS, ensure_dirs, read_json
from .plots import PALETTE, _save, _short_label

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)

ERROR_DIR = RESULTS / "error_analysis"
REVERSIBLE = {"EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}

NEGATION_RE = re.compile(
    r"\b(not|no|never|none|neither|nor|without|cannot|can't|don't|doesn't|"
    r"isn't|aren't|wasn't|weren't|won't|wouldn't|shouldn't|couldn't)\b",
    re.IGNORECASE,
)
QUANTIFIER_RE = re.compile(
    r"\b(all|every|each|some|any|most|many|few|several|both|only|"
    r"at least|at most|more than|less than|none)\b",
    re.IGNORECASE,
)
CONTRAST_RE = re.compile(
    r"\b(but|however|although|though|despite|yet|while|whereas|instead|except)\b",
    re.IGNORECASE,
)
TEMPORAL_RE = re.compile(
    r"(\d|\b(first|last|new|old|former|later|earlier|before|after|"
    r"year|years|century|decade|recent|previous|next)\b)",
    re.IGNORECASE,
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", str(text).lower()))


def jaccard(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def surface_category(row: pd.Series) -> str:
    text = f"{row['text1']} {row['text2']}"
    if NEGATION_RE.search(text):
        return "negation"
    if QUANTIFIER_RE.search(text):
        return "quantifier/scope"
    if CONTRAST_RE.search(text):
        return "contrast"
    if TEMPORAL_RE.search(text):
        return "number/time"
    overlap = row["jaccard"]
    if overlap >= 0.6:
        return "high lexical overlap"
    if overlap <= 0.15:
        return "low lexical overlap"
    return "other"


def error_type(gold: str, predicted: str) -> str:
    pair = {gold, predicted}
    if pair == {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}:
        return "direction flip"
    if "NEGATIVE_OTHER" in pair:
        return "NEG / reversible confusion"
    if "EQUIVALENCE" in pair and pair & {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}:
        return "equivalence / entailment confusion"
    return "other confusion"


def load_predictions(run: str) -> pd.DataFrame:
    path = RESULTS / run / "predictions_dev_detailed.csv"
    frame = pd.read_csv(path)
    reference = pd.read_csv(DEV_REFERENCE)
    frame = frame.merge(
        reference[["instance_id", "reverse_pair_id"]],
        on="instance_id",
        how="left",
        validate="one_to_one",
    )
    frame["correct"] = frame["label"] == frame["pred_label"]
    frame["jaccard"] = [jaccard(a, b) for a, b in zip(frame["text1"], frame["text2"])]
    frame["error_type"] = [
        error_type(gold, pred) if gold != pred else "correct"
        for gold, pred in zip(frame["label"], frame["pred_label"])
    ]
    frame["surface_category"] = frame.apply(surface_category, axis=1)
    return frame


def confusion_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    errors = frame[~frame["correct"]]
    table = (
        errors.groupby(["label", "pred_label"])
        .agg(count=("instance_id", "size"), mean_confidence=("confidence", "mean"))
        .reset_index()
        .rename(columns={"label": "gold", "pred_label": "predicted"})
        .sort_values("count", ascending=False)
    )
    return table


def pair_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    reversible = frame[frame["label"].isin(REVERSIBLE)].copy()
    reversible = reversible[reversible["reverse_pair_id"].notna()].copy()
    by_id = reversible.set_index("instance_id")

    rows = []
    seen = set()
    for instance_id, row in by_id.iterrows():
        reverse_id = row["reverse_pair_id"]
        if reverse_id in seen or reverse_id not in by_id.index:
            continue
        other = by_id.loc[reverse_id]
        first, second = row, other
        seen.add(instance_id)
        seen.add(reverse_id)
        soft_ok = (
            first["pred_label"] in REVERSIBLE
            and second["pred_label"] == REVERSE[first["pred_label"]]
        )
        hard_ok = first["correct"] and second["correct"]
        one_correct = bool(first["correct"]) ^ bool(second["correct"])
        rows.append(
            {
                "first_id": first.name,
                "second_id": second.name,
                "pair_id": first["pair_id"],
                "first_text": first["text1"],
                "first_second_text": first["text2"],
                "first_gold": first["label"],
                "second_gold": second["label"],
                "first_pred": first["pred_label"],
                "second_pred": second["pred_label"],
                "soft_consistent": soft_ok,
                "hard_correct": hard_ok,
                "one_correct": one_correct,
                "outcome": (
                    "both correct"
                    if hard_ok
                    else "one correct"
                    if one_correct
                    else "soft-consistent but wrong"
                    if soft_ok
                    else "inconsistent and wrong"
                ),
            }
        )
    columns = [
        "first_id", "second_id", "pair_id", "first_text", "first_second_text",
        "first_gold", "second_gold", "first_pred", "second_pred",
        "soft_consistent", "hard_correct", "one_correct", "outcome",
    ]
    return pd.DataFrame(rows, columns=columns)


def _md_escape(text: object, limit: int = 90) -> str:
    value = str(text).replace("|", "\\|").replace("\n", " ")
    return value[:limit] + ("…" if len(value) > limit else "")


def markdown_table(frame: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_md_escape(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def plot_error_types(frames: dict[str, pd.DataFrame], stem: str) -> None:
    rows = []
    for name, frame in frames.items():
        counts = frame.loc[~frame["correct"], "error_type"].value_counts()
        for error, count in counts.items():
            rows.append({"model": name, "error_type": error, "count": count})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    sns.barplot(
        data=table,
        x="error_type",
        y="count",
        hue="model",
        palette=PALETTE,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Number of dev errors")
    ax.set_title("Error types on the official dev set")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, stem)


def plot_surface_categories(frames: dict[str, pd.DataFrame], stem: str) -> None:
    rows = []
    for name, frame in frames.items():
        counts = frame.loc[~frame["correct"], "surface_category"].value_counts()
        for category, count in counts.items():
            rows.append({"model": name, "category": category, "count": count})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    sns.barplot(
        data=table,
        x="category",
        y="count",
        hue="model",
        palette=PALETTE,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Number of dev errors")
    ax.set_title("Surface characteristics of misclassified dev pairs")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, stem)


def top_examples(frame: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    errors = frame[~frame["correct"]].copy()
    return errors.sort_values("confidence", ascending=False).head(n)


def build_run_report(run: str, frame: pd.DataFrame) -> str:
    payload = read_json(RESULTS / run / "metrics.json")
    report = payload["dev_final"]
    metrics = {
        "Weighted F1": report["weighted_f1"],
        "SoftCons": report["soft_cons"],
        "HardCons": report["hard_cons"],
        "Macro F1": report["classification"]["macro_f1"],
        "Accuracy": report["classification"]["accuracy"],
    }
    lines = [f"# Error analysis — {run}", ""]
    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for name, value in metrics.items():
        lines.append(f"| {name} | {value:.4f} |")

    lines += ["", "## Confusion pairs", ""]
    pairs = confusion_pairs(frame)
    lines.append(
        markdown_table(
            pairs.head(20),
            ["gold", "predicted", "count", "mean_confidence"],
            ["Gold", "Predicted", "Count", "Mean confidence"],
        )
    )

    lines += ["", "## Error types", ""]
    type_counts = frame.loc[~frame["correct"], "error_type"].value_counts()
    lines.append("| Error type | Count |")
    lines.append("|---|---:|")
    for name, count in type_counts.items():
        lines.append(f"| {name} | {count} |")

    lines += ["", "## Surface categories (heuristic)", ""]
    category_counts = frame.loc[~frame["correct"], "surface_category"].value_counts()
    lines.append("| Category | Count |")
    lines.append("|---|---:|")
    for name, count in category_counts.items():
        lines.append(f"| {name} | {count} |")

    lines += ["", "## Most confident errors", ""]
    examples = top_examples(frame, 20)
    lines.append(
        markdown_table(
            examples,
            ["text1", "text2", "label", "pred_label", "confidence", "error_type"],
            ["Text 1", "Text 2", "Gold", "Predicted", "Confidence", "Type"],
        )
    )

    pairs_frame = pair_analysis(frame)
    lines += ["", "## Reversible-pair outcomes", ""]
    outcome_counts = pairs_frame["outcome"].value_counts()
    lines.append("| Pair outcome | Count |")
    lines.append("|---|---:|")
    for name, count in outcome_counts.items():
        lines.append(f"| {name} | {count} |")
    lines.append(
        f"\nReversible pairs analysed: **{len(pairs_frame)}**; "
        f"soft-consistent: **{pairs_frame['soft_consistent'].mean():.1%}**; "
        f"hard-correct: **{pairs_frame['hard_correct'].mean():.1%}**."
    )
    return "\n".join(lines) + "\n"


def comparison_report(frames: dict[str, pd.DataFrame]) -> str:
    """Compare error composition between the available runs."""
    lines = ["# Error analysis — before/after comparison", ""]
    if "baseline" not in frames or "optimized" not in frames:
        lines.append("Both runs are required for a comparison.")
        return "\n".join(lines) + "\n"

    baseline, optimized = frames["baseline"], frames["optimized"]
    rows = []
    for run, frame in frames.items():
        errors = frame.loc[~frame["correct"]]
        counts = errors["error_type"].value_counts()
        rows.append(
            {
                "run": run,
                "errors": len(errors),
                "direction flips": int(counts.get("direction flip", 0)),
                "negative/reversible": int(counts.get("NEG / reversible confusion", 0)),
                "equivalence/entailment": int(counts.get("equivalence / entailment confusion", 0)),
                "other": int(counts.get("other", 0)),
            }
        )
    lines += ["## Error type composition", "", markdown_table(
        pd.DataFrame(rows),
        ["run", "errors", "direction flips", "negative/reversible", "equivalence/entailment", "other"],
        ["Run", "Errors", "Direction flips", "NEG / reversible", "Equiv / entailment", "Other"],
    ), ""]

    pair_rows = []
    for run, frame in frames.items():
        pairs = pair_analysis(frame)
        counts = pairs["outcome"].value_counts()
        pair_rows.append(
            {
                "run": run,
                "pairs": len(pairs),
                "both correct": int(counts.get("both correct", 0)),
                "one correct": int(counts.get("one correct", 0)),
                "soft-consistent but wrong": int(counts.get("soft-consistent but wrong", 0)),
                "inconsistent and wrong": int(counts.get("inconsistent and wrong", 0)),
            }
        )
    lines += ["## Reversible-pair outcomes", "", markdown_table(
        pd.DataFrame(pair_rows),
        ["run", "pairs", "both correct", "one correct", "soft-consistent but wrong", "inconsistent and wrong"],
        ["Run", "Pairs", "Both correct", "One correct", "Soft-consistent but wrong", "Inconsistent and wrong"],
    ), ""]

    confusion_rows = []
    gold_labels = [label for label in LABELS if label in baseline["label"].unique()]
    for gold in gold_labels:
        for predicted in LABELS:
            if gold == predicted:
                continue
            base_count = int(((baseline["label"] == gold) & (baseline["pred_label"] == predicted)).sum())
            opt_count = int(((optimized["label"] == gold) & (optimized["pred_label"] == predicted)).sum())
            confusion_rows.append(
                {
                    "gold": gold,
                    "predicted": predicted,
                    "baseline": base_count,
                    "optimized": opt_count,
                    "change": opt_count - base_count,
                }
            )
    table = pd.DataFrame(confusion_rows).sort_values(["change", "baseline"], ascending=[True, False])
    lines += ["## Largest reductions in confusion pairs", "", markdown_table(
        table.head(10),
        ["gold", "predicted", "baseline", "optimized", "change"],
        ["Gold", "Predicted", "Baseline", "Optimized", "Change"],
    ), ""]
    lines += ["## Largest increases in confusion pairs", "", markdown_table(
        table.tail(10).iloc[::-1],
        ["gold", "predicted", "baseline", "optimized", "change"],
        ["Gold", "Predicted", "Baseline", "Optimized", "Change"],
    ), ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_dirs()
    ERROR_DIR.mkdir(parents=True, exist_ok=True)

    frames = {}
    for run in ("baseline", "optimized"):
        path = RESULTS / run / "predictions_dev_detailed.csv"
        if not path.exists():
            print(f"Skipping {run}: {path} not found")
            continue
        frame = load_predictions(run)
        frames[run] = frame
        frame.to_csv(ERROR_DIR / f"{run}_errors.csv", index=False)
        confusion_pairs(frame).to_csv(ERROR_DIR / f"{run}_confusion_pairs.csv", index=False)
        pair_analysis(frame).to_csv(ERROR_DIR / f"{run}_pairs.csv", index=False)
        (ERROR_DIR / f"{run}_report.md").write_text(build_run_report(run, frame), encoding="utf-8")
        print(f"Wrote error analysis for {run}")

    if frames:
        combined_confusions = []
        for run, frame in frames.items():
            table = confusion_pairs(frame)
            table.insert(0, "model", run)
            combined_confusions.append(table)
        pd.concat(combined_confusions, ignore_index=True).to_csv(
            ERROR_DIR / "confusion_pairs_all.csv", index=False
        )
        plot_error_types(frames, "error_types")
        plot_surface_categories(frames, "error_surface_categories")
        (ERROR_DIR / "comparison.md").write_text(comparison_report(frames), encoding="utf-8")
        print("Wrote", ERROR_DIR / "comparison.md")

    print("Error analysis written to", ERROR_DIR)


if __name__ == "__main__":
    main()
