"""Summarise optimization stability across seeds and warmup settings.

The HPO winner uses a high learning rate and no classifier dropout.  Its first
optimizer steps are sensitive to batch order, so some full-data runs fail to
converge.  This script collects every full-data run, reports final training loss
and dev metrics, and plots the trajectories.  The analysis is descriptive: the
primary model keeps the pre-registered seed 42 and the 10% warmup stabilisation,
while all other runs are reported as a sensitivity check.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import FIGURES, RESULTS

RUNS = [
    ("T11 · warmup 1% · seed 42", RESULTS / "seed_42_warmup001"),
    ("T11 · warmup 1% · seed 43", RESULTS / "seed_43"),
    ("T11 · warmup 1% · seed 44", RESULTS / "seed_44"),
    ("T11 · warmup 1% · seed 45", RESULTS / "seed_45"),
    ("T11 · warmup 10% · seed 42", RESULTS / "optimized"),
    ("T11 · warmup 10% · seed 42 (rerun)", RESULTS / "warmup_seed_42"),
    ("T11 · warmup 10% · seed 43", RESULTS / "warmup_seed_43"),
]

CONVERGED_TRAIN_LOSS = 0.5


def load_run(label: str, run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.json"
    history_path = run_dir / "history.csv"
    if not metrics_path.exists() or not history_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())
    history = pd.read_csv(history_path)
    config = metrics["config"]
    report = metrics["dev_final"]
    return {
        "run": label,
        "seed": config["seed"],
        "warmup_ratio": config["warmup_ratio"],
        "final_train_loss": float(history["train_loss"].iloc[-1]),
        "dev_weighted_f1": report["weighted_f1"],
        "dev_soft_cons": report["soft_cons"],
        "dev_hard_cons": report["hard_cons"],
        "dev_macro_f1": report["classification"]["macro_f1"],
        "dev_accuracy": report["classification"]["accuracy"],
        "history": history,
    }


def main() -> None:
    runs = [run for label, path in RUNS if (run := load_run(label, path)) is not None]
    if not runs:
        print("No runs found.")
        return

    table = pd.DataFrame(
        [
            {
                "run": run["run"],
                "seed": run["seed"],
                "warmup_ratio": run["warmup_ratio"],
                "final_train_loss": run["final_train_loss"],
                "dev_weighted_f1": run["dev_weighted_f1"],
                "dev_soft_cons": run["dev_soft_cons"],
                "dev_hard_cons": run["dev_hard_cons"],
                "dev_macro_f1": run["dev_macro_f1"],
                "dev_accuracy": run["dev_accuracy"],
                "converged": run["final_train_loss"] < CONVERGED_TRAIN_LOSS,
            }
            for run in runs
        ]
    )
    table.to_csv(RESULTS / "stability_summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for axis, warmup in zip(axes, (0.01, 0.1)):
        subset = [run for run in runs if abs(run["warmup_ratio"] - warmup) < 1e-9]
        for run in subset:
            marker = "o" if run["final_train_loss"] < CONVERGED_TRAIN_LOSS else "X"
            line_style = "-" if run["final_train_loss"] < CONVERGED_TRAIN_LOSS else "--"
            axis.plot(
                run["history"]["epoch"],
                run["history"]["dev_weighted_f1"],
                marker=marker,
                linestyle=line_style,
                label=run["run"],
            )
        axis.set_title(f"Warmup {int(round(warmup * 100))}%")
        axis.set_xlabel("Epoch")
        axis.set_xticks([1, 2, 3])
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Dev Weighted F1")
    axes[0].set_ylim(0.0, 1.0)
    fig.suptitle(
        "Optimization stability of the selected configuration (full training set)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "seed_stability.png", dpi=200)
    fig.savefig(FIGURES / "seed_stability.pdf")
    plt.close(fig)
    print("Wrote figures/seed_stability.png and results/stability_summary.csv")

    summary = {
        "converged_train_loss_threshold": CONVERGED_TRAIN_LOSS,
        "runs": table.drop(columns=["history"], errors="ignore").to_dict(orient="records"),
    }
    (RESULTS / "stability_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
