"""Shared constants and small utilities for the ModernBERT DiCo-NLI experiments."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
MODELS = PROJECT_ROOT / "models"
FIGURES = PROJECT_ROOT / "figures"

TRAIN_CSV = DATA_RAW / "dico_nli_train_track1_participant_labeled.csv"
DEV_CSV = DATA_RAW / "dico_nli_dev_track1_participant_labeled.csv"
TRAIN_REFERENCE = DATA_RAW / "dico_nli_train_track1_reference.csv"
DEV_REFERENCE = DATA_RAW / "dico_nli_dev_track1_reference.csv"

# Fixed order used everywhere (matches evaluation_functions.labels.ALL_LABELS).
LABELS = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

MODEL_NAME = "answerdotai/ModernBERT-base"


def build_config(overrides: dict | None = None) -> dict:
    """Default configuration, matching the team starter-kit recipe.

    Effective batch size is 64 (16 per device x 4 accumulation steps), which is
    the batch size used in the organizers' example command.  Sequences are
    capped at 32 tokens; the longest training pair is 29 tokens.
    """
    config = {
        "run_name": "baseline",
        "model_name": MODEL_NAME,
        "max_length": 32,
        "learning_rate": 5e-5,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3,
        "weight_decay": 1e-5,
        "dropout": 0.1,
        "warmup_ratio": 0.01,
        "max_grad_norm": 1.0,
        "seed": 42,
        "precision": "bf16",
        "num_workers": 2,
        "eval_batch_size": 64,
    }
    if overrides:
        config.update(overrides)
    config["effective_batch_size"] = (
        config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    )
    return config


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch as far as practical."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(payload: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    for path in (DATA_PROCESSED, RESULTS, MODELS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
