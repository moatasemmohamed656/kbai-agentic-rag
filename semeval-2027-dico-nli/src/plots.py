"""Generate all figures for the ModernBERT DiCo-NLI report.

Run after the baseline, HPO and final optimized runs have produced their
metrics/prediction files:

    python -m src.plots
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .common import FIGURES, LABELS, RESULTS, ensure_dirs, read_json

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

METRIC_LABELS = {
    "weighted_f1": "Weighted F1",
    "soft_cons": "SoftCons",
    "hard_cons": "HardCons",
}
PALETTE = {"baseline": "#4C72B0", "optimized": "#DD8452"}


def _save(fig, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _metric_prefix(history: pd.DataFrame) -> str:
    return "dev" if "dev_weighted_f1" in history.columns else "val"


def plot_curves(run_dir: str | Path, title: str, stem: str) -> None:
    run_dir = Path(run_dir)
    history = pd.read_csv(run_dir / "history.csv")
    prefix = _metric_prefix(history)
    epochs = history["epoch"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    loss_col = f"{prefix}_loss"
    if loss_col in history.columns:
        axes[0].plot(epochs, history[loss_col], marker="s", label=f"{prefix.title()} loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend(frameon=False)
    axes[0].set_xticks(epochs)

    for metric, label in METRIC_LABELS.items():
        column = f"{prefix}_{metric}"
        if column in history.columns:
            axes[1].plot(epochs, history[column], marker="o", label=label)
    axes[1].set_title("Dev/validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].set_xticks(epochs)

    axes[2].plot(epochs, history["learning_rate"], marker="o", color="#55A868")
    axes[2].set_title("Learning-rate schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[2].set_xticks(epochs)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, stem)


def _confusion_data(metrics_path: str | Path) -> tuple[np.ndarray, list[str]]:
    payload = read_json(metrics_path)
    report = payload.get("dev_final") or payload.get("val_final")
    if report is None:
        raise ValueError(f"No dev/val report in {metrics_path}")
    matrix = report["classification"]["confusion_matrix"]
    labels = [label for label in LABELS if label in matrix]
    array = np.array([[matrix[gold][pred] for pred in labels] for gold in labels])
    return array, labels


def _short_label(label: str) -> str:
    return {
        "EQUIVALENCE": "EQUIV",
        "FORWARD_ENTAILMENT": "FWD",
        "BACKWARD_ENTAILMENT": "BWD",
        "NEGATIVE_OTHER": "NEG",
    }.get(label, label)


def plot_confusion(metrics_path: str | Path, title: str, stem: str) -> None:
    matrix, labels = _confusion_data(metrics_path)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = matrix / np.maximum(row_sums, 1)
    annotations = np.empty_like(matrix, dtype=object)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            annotations[row, col] = f"{matrix[row, col]}\n({normalized[row, col]:.0%})"

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    sns.heatmap(
        normalized,
        annot=annotations,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row-normalised rate"},
        xticklabels=[_short_label(label) for label in labels],
        yticklabels=[_short_label(label) for label in labels],
        ax=ax,
        linewidths=0.6,
        linecolor="white",
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Gold label")
    ax.set_title(title, pad=12)
    fig.tight_layout()
    _save(fig, stem)


def plot_comparison(baseline_metrics: str | Path, optimized_metrics: str | Path, stem: str) -> pd.DataFrame:
    rows = []
    for name, path in (("baseline", baseline_metrics), ("optimized", optimized_metrics)):
        payload = read_json(path)
        report = payload["dev_final"]
        rows.append(
            {
                "model": name,
                "weighted_f1": report["weighted_f1"],
                "soft_cons": report["soft_cons"],
                "hard_cons": report["hard_cons"],
                "macro_f1": report["classification"]["macro_f1"],
                "accuracy": report["classification"]["accuracy"],
            }
        )
    frame = pd.DataFrame(rows).set_index("model")
    frame.to_csv(RESULTS / "comparison_metrics.csv")

    metrics = ["weighted_f1", "soft_cons", "hard_cons"]
    labels = [METRIC_LABELS[metric] for metric in metrics]
    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    baseline_values = frame.loc["baseline", metrics].to_numpy()
    optimized_values = frame.loc["optimized", metrics].to_numpy()
    bars_one = ax.bar(x - width / 2, baseline_values, width, label="Baseline", color=PALETTE["baseline"])
    bars_two = ax.bar(x + width / 2, optimized_values, width, label="Optimized", color=PALETTE["optimized"])

    for bars in (bars_one, bars_two):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    for index in range(len(metrics)):
        delta = optimized_values[index] - baseline_values[index]
        ax.annotate(
            f"Δ {delta:+.3f}",
            xy=(x[index], max(baseline_values[index], optimized_values[index]) + 0.075),
            ha="center",
            fontsize=9,
            color="#333333",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Before vs. after hyperparameter optimization (official dev set)")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    _save(fig, stem)
    return frame


def plot_before_after_curves(baseline_dir: str | Path, optimized_dir: str | Path, stem: str) -> None:
    baseline = pd.read_csv(Path(baseline_dir) / "history.csv")
    optimized = pd.read_csv(Path(optimized_dir) / "history.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    for metric, label in METRIC_LABELS.items():
        axis = axes[list(METRIC_LABELS).index(metric)]
        axis.plot(
            baseline["epoch"],
            baseline[f"dev_{metric}"],
            marker="o",
            label="Baseline",
            color=PALETTE["baseline"],
        )
        axis.plot(
            optimized["epoch"],
            optimized[f"dev_{metric}"],
            marker="s",
            label="Optimized",
            color=PALETTE["optimized"],
        )
        axis.set_title(label + " on dev")
        axis.set_xlabel("Epoch")
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(sorted(set(baseline["epoch"]) | set(optimized["epoch"])))
        axis.legend(frameon=False, loc="lower right")

    fig.suptitle("Dev-set learning curves: baseline vs. optimized", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, stem)


def _level_order(series: pd.Series) -> list:
    values = sorted(series.dropna().unique().tolist())
    return values


def plot_hpo_effects(trials_path: str | Path, stem: str) -> None:
    trials = pd.read_csv(trials_path)
    trials = trials[trials["status"] == "ok"].copy()
    specs = [
        ("learning_rate", "Learning rate", [1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4]),
        ("effective_batch_size", "Effective batch size", [16, 32, 64]),
        ("num_train_epochs", "Epochs", [2, 3, 4, 5]),
        ("weight_decay", "Weight decay", [0.0, 1e-5, 1e-4, 1e-3, 1e-2]),
        ("dropout", "Classifier dropout", [0.0, 0.1, 0.2, 0.3]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.0))
    score_min = trials["val_weighted_f1"].min()
    score_max = trials["val_weighted_f1"].max()
    lower = max(0.0, score_min - 0.08)
    upper = min(1.0, score_max + 0.06)
    for axis, (column, title, order) in zip(axes.flat, specs):
        present = [value for value in order if value in set(trials[column])]
        positions = np.arange(len(present))
        means, errors = [], []
        for value in present:
            subset = trials.loc[trials[column] == value, "val_weighted_f1"]
            means.append(subset.mean())
            errors.append(subset.std(ddof=1) if len(subset) > 1 else 0.0)
        axis.errorbar(
            positions,
            means,
            yerr=errors,
            fmt="o-",
            color="#3C5A6B",
            ecolor="#7AA6C2",
            elinewidth=2,
            capsize=4,
            markersize=7,
            zorder=2,
        )
        for position, value in zip(positions, present):
            subset = trials.loc[trials[column] == value, "val_weighted_f1"]
            jitter = np.linspace(-0.12, 0.12, len(subset)) if len(subset) > 1 else [0.0]
            axis.scatter(
                position + np.asarray(jitter),
                subset,
                color="#243746",
                s=22,
                zorder=3,
                alpha=0.8,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels([f"{value:g}" for value in present], rotation=0)
        axis.set_title(title)
        axis.set_ylabel("Validation Weighted F1")
        axis.set_ylim(lower, upper)
        baseline_rows = trials.loc[trials["trial"] == 0, "val_weighted_f1"]
        if len(baseline_rows):
            axis.axhline(
                float(baseline_rows.iloc[0]),
                color="#DD8452",
                linestyle="--",
                linewidth=1.1,
                alpha=0.8,
            )

    # Last panel: validation ranking with the selected trial highlighted.
    ranked = trials.sort_values("val_weighted_f1", ascending=True)
    colors = ["#DD8452" if row["trial"] == ranked["trial"].iloc[-1] else "#9DB4C0" for _, row in ranked.iterrows()]
    axes.flat[-1].barh(
        [f"T{int(row['trial']):02d}" for _, row in ranked.iterrows()],
        ranked["val_weighted_f1"],
        color=colors,
        edgecolor="#3C5A6B",
    )
    axes.flat[-1].set_title("Validation ranking")
    axes.flat[-1].set_xlabel("Validation Weighted F1")
    axes.flat[-1].set_xlim(lower, upper)

    fig.suptitle("Hyperparameter effects (marginal means; dots are individual trials)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, stem)


def plot_hpo_ranking(trials_path: str | Path, stem: str) -> None:
    trials = pd.read_csv(trials_path)
    trials = trials[trials["status"] == "ok"].copy()
    ranked = trials.sort_values("val_weighted_f1", ascending=False).reset_index(drop=True)
    best_trial = int(ranked.iloc[0]["trial"])

    fig, ax = plt.subplots(figsize=(9.0, 0.45 * len(ranked) + 1.6))
    labels = [
        f"T{int(row.trial):02d}  lr={row.learning_rate:g}  bs={int(row.effective_batch_size)}  "
        f"ep={int(row.num_train_epochs)}  wd={row.weight_decay:g}  do={row.dropout:g}"
        for row in ranked.itertuples()
    ]
    colors = ["#DD8452" if int(row.trial) == best_trial else "#9DB4C0" for row in ranked.itertuples()]
    ax.barh(labels[::-1], ranked["val_weighted_f1"][::-1], color=colors[::-1], edgecolor="#3C5A6B")
    for index, value in enumerate(ranked["val_weighted_f1"][::-1]):
        ax.text(value + 0.005, index, f"{value:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Validation Weighted F1")
    ax.set_title("HPO trial ranking (best in orange)")
    fig.tight_layout()
    _save(fig, stem)


def plot_val_dev_scatter(trials_path: str | Path, stem: str) -> None:
    trials = pd.read_csv(trials_path)
    trials = trials[trials["status"] == "ok"].copy()
    if "dev_weighted_f1" not in trials.columns or trials["dev_weighted_f1"].isna().all():
        return
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    sns.scatterplot(
        data=trials,
        x="val_weighted_f1",
        y="dev_weighted_f1",
        hue="num_train_epochs",
        palette="viridis",
        s=80,
        ax=ax,
        edgecolor="white",
    )
    correlation = trials["val_weighted_f1"].corr(trials["dev_weighted_f1"])
    ax.set_xlabel("Internal-validation Weighted F1")
    ax.set_ylabel("Dev Weighted F1 (diagnostic only)")
    ax.set_title(f"HPO selection vs. dev performance (r = {correlation:.2f})")
    ax.legend(title="Epochs", frameon=False)
    fig.tight_layout()
    _save(fig, stem)


def plot_per_label(baseline_metrics: str | Path, optimized_metrics: str | Path, stem: str) -> None:
    baseline = read_json(baseline_metrics)["dev_final"]["classification"]["per_label"]
    optimized = read_json(optimized_metrics)["dev_final"]["classification"]["per_label"]
    labels = [label for label in LABELS if label in baseline]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.bar(
        x - width / 2,
        [baseline[label]["f1"] for label in labels],
        width,
        label="Baseline",
        color=PALETTE["baseline"],
    )
    ax.bar(
        x + width / 2,
        [optimized[label]["f1"] for label in labels],
        width,
        label="Optimized",
        color=PALETTE["optimized"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(label) for label in labels])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1")
    ax.set_title("Per-label F1 on the official dev set")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, stem)


def main() -> None:
    ensure_dirs()
    FIGURES.mkdir(parents=True, exist_ok=True)

    baseline_dir = RESULTS / "baseline"
    optimized_dir = RESULTS / "optimized"
    baseline_metrics = baseline_dir / "metrics.json"
    optimized_metrics = optimized_dir / "metrics.json"
    trials_path = RESULTS / "hpo" / "trials.csv"

    if baseline_metrics.exists():
        plot_curves(baseline_dir, "Baseline ModernBERT-base: training and dev curves", "baseline_curves")
        plot_confusion(baseline_metrics, "Baseline confusion matrix (dev)", "baseline_confusion")

    if trials_path.exists():
        plot_hpo_effects(trials_path, "hpo_effects")
        plot_hpo_ranking(trials_path, "hpo_ranking")
        plot_val_dev_scatter(trials_path, "hpo_val_vs_dev")

    if optimized_metrics.exists():
        plot_curves(optimized_dir, "Optimized ModernBERT-base: training and dev curves", "optimized_curves")
        plot_confusion(optimized_metrics, "Optimized confusion matrix (dev)", "optimized_confusion")
        if baseline_metrics.exists():
            plot_comparison(baseline_metrics, optimized_metrics, "before_after_comparison")
            plot_before_after_curves(baseline_dir, optimized_dir, "before_after_curves")
            plot_per_label(baseline_metrics, optimized_metrics, "per_label_f1")

    print("Figures written to", FIGURES)


if __name__ == "__main__":
    main()
