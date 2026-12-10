"""Create the pair-disjoint internal train/validation split used for HPO."""

from __future__ import annotations

import pandas as pd

from .common import DATA_PROCESSED, TRAIN_CSV, ensure_dirs
from .data import load_labeled_csv, make_internal_split


def main() -> None:
    ensure_dirs()
    train_df = load_labeled_csv(TRAIN_CSV)
    train_part, val_part, val_pairs = make_internal_split(
        train_df, val_fraction=0.15, seed=42
    )

    train_path = DATA_PROCESSED / "train_hpo.csv"
    val_path = DATA_PROCESSED / "val_hpo.csv"
    train_part.to_csv(train_path, index=False)
    val_part.to_csv(val_path, index=False)

    summary = pd.DataFrame(
        [
            {"split": "train_hpo", "instances": len(train_part), "pairs": train_part["pair_id"].nunique()},
            {"split": "val_hpo", "instances": len(val_part), "pairs": len(val_pairs)},
        ]
    )
    print(summary.to_string(index=False))
    combined = pd.concat(
        [
            train_part.assign(split="train_hpo"),
            val_part.assign(split="val_hpo"),
        ],
        ignore_index=True,
    )
    print("\nLabel distribution:")
    print(pd.crosstab(combined["split"], combined["label"]))
    print(f"\nWrote {train_path} and {val_path}")


if __name__ == "__main__":
    main()
