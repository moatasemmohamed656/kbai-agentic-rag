"""Compare final-epoch and best-epoch HPO selection.

The main HPO protocol selects a configuration by its final-epoch validation
score.  This diagnostic checks whether early stopping within a trial would have
changed the ranking, and records the best epoch per trial.
"""

from __future__ import annotations

import pandas as pd

from .common import RESULTS, read_json


def main() -> None:
    trials = pd.read_csv(RESULTS / "hpo" / "trials.csv")
    rows = []
    for _, trial in trials.iterrows():
        history_path = RESULTS / "hpo" / trial["trial_name"] / "history.csv"
        if not history_path.exists():
            continue
        history = pd.read_csv(history_path)
        if "val_weighted_f1" not in history.columns:
            continue
        best_index = history["val_weighted_f1"].idxmax()
        best_row = history.loc[best_index]
        rows.append(
            {
                "trial": int(trial["trial"]),
                "learning_rate": trial["learning_rate"],
                "effective_batch_size": trial["effective_batch_size"],
                "num_train_epochs": trial["num_train_epochs"],
                "weight_decay": trial["weight_decay"],
                "dropout": trial["dropout"],
                "final_val_f1": trial["val_weighted_f1"],
                "best_val_f1": best_row["val_weighted_f1"],
                "best_epoch": int(best_row["epoch"]),
                "best_val_soft_cons": best_row["val_soft_cons"],
                "best_val_hard_cons": best_row["val_hard_cons"],
                "dev_weighted_f1": trial.get("dev_weighted_f1"),
            }
        )
    frame = pd.DataFrame(rows).sort_values("best_val_f1", ascending=False)
    output = RESULTS / "hpo" / "trials_best_epoch.csv"
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nWrote {output}")

    final_best = frame.sort_values("final_val_f1", ascending=False).iloc[0]
    epoch_best = frame.iloc[0]
    print(
        "\nFinal-epoch winner: "
        f"T{int(final_best['trial']):02d} ({final_best['final_val_f1']:.4f})"
    )
    print(
        "Best-epoch winner:   "
        f"T{int(epoch_best['trial']):02d} at epoch {int(epoch_best['best_epoch'])} "
        f"({epoch_best['best_val_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
