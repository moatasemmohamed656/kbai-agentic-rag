"""Dataset loading, grouped splitting and dynamic-padding collation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import LABELS, LABEL2ID


def load_labeled_csv(path: str | Path) -> pd.DataFrame:
    """Load a participant-labelled CSV and attach integer label ids.

    Only ``text1`` and ``text2`` are used as model inputs.  Identifier
    columns are kept for scoring/bookkeeping and never passed to the model.
    """
    df = pd.read_csv(path)
    required = {"instance_id", "pair_id", "text1", "text2", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in {path}: {sorted(unknown)}")
    df["label_id"] = df["label"].map(LABEL2ID).astype(int)
    return df


def load_reference_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _pair_type(label_set: set[str]) -> str:
    if "NEGATIVE_OTHER" in label_set:
        return "NEGATIVE"
    if label_set == {"EQUIVALENCE"}:
        return "EQUIVALENCE"
    return "DIRECTIONAL"


def make_internal_split(
    train_df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Create a pair-disjoint, roughly label-balanced train/validation split.

    Every ``pair_id`` is assigned as a unit, so an ordered pair and its reversed
    counterpart can never be split across the two subsets.  Splitting is
    stratified over three source-pair types (equivalence, directional,
    negative).
    """
    pair_labels = train_df.groupby("pair_id")["label"].agg(lambda s: set(s))
    pair_types = pair_labels.map(_pair_type)

    rng = np.random.default_rng(seed)
    val_pairs: list[str] = []
    for pair_type in sorted(pair_types.unique()):
        groups = np.array(sorted(pair_types[pair_types == pair_type].index.tolist()))
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_fraction)))
        val_pairs.extend(groups[:n_val].tolist())

    val_mask = train_df["pair_id"].isin(val_pairs)
    train_part = train_df.loc[~val_mask].reset_index(drop=True)
    val_part = train_df.loc[val_mask].reset_index(drop=True)

    overlap = set(train_part["pair_id"]) & set(val_part["pair_id"])
    if overlap:
        raise RuntimeError(f"Pair leakage detected: {sorted(overlap)[:5]}")

    return train_part, val_part, sorted(val_pairs)


class PairDataset(Dataset):
    """Tokenized (text1, text2) pairs with integer labels."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text1"].tolist(),
            self.df["text2"].tolist(),
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        self.labels = self.df["label_id"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        item["idx"] = index
        return item


class DynamicPaddingCollator:
    """Picklable collator: pad each batch only to its longest sequence."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full(
            (len(batch), max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor([item["labels"] for item in batch], dtype=torch.long),
            "idx": torch.tensor([item["idx"] for item in batch], dtype=torch.long),
        }


def make_collate_fn(pad_token_id: int) -> DynamicPaddingCollator:
    return DynamicPaddingCollator(pad_token_id)
