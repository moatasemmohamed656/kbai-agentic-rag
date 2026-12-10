"""Run the official DiCo-NLI scorer for saved dev predictions."""

from __future__ import annotations

from pathlib import Path

from evaluation_functions.scorer import score_files

from .common import DEV_REFERENCE, RESULTS


def main() -> None:
    for run in ("baseline", "optimized"):
        predictions = RESULTS / run / "predictions_dev.csv"
        if not predictions.exists():
            print(f"Skipping {run}: {predictions} not found")
            continue
        output_dir = RESULTS / run / "scores"
        report = score_files(DEV_REFERENCE, predictions, output_dir=output_dir)
        print(
            f"{run}: weighted_f1={report.weighted_f1:.6f} "
            f"soft_cons={report.soft_cons:.6f} hard_cons={report.hard_cons:.6f} "
            f"-> {output_dir}"
        )


if __name__ == "__main__":
    main()
