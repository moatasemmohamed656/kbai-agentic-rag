"""Random-search hyperparameter optimization for ModernBERT on DiCo-NLI.

The search covers the five dimensions requested in the project brief:
learning rate, effective batch size, epochs, weight decay and classifier
dropout.  Trials are run in separate processes so GPU memory is released
between runs; each trial is scored on a pair-disjoint internal validation
split, never on the official dev set.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    DATA_PROCESSED,
    DEV_CSV,
    DEV_REFERENCE,
    PROJECT_ROOT,
    RESULTS,
    TRAIN_REFERENCE,
    build_config,
    ensure_dirs,
    read_json,
    save_json,
)


LEARNING_RATES = [1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4]
EFFECTIVE_BATCHES = [16, 32, 64]
EPOCHS = [2, 3, 4, 5]
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
DROPOUTS = [0.0, 0.1, 0.2, 0.3]

TRAIN_HPO = DATA_PROCESSED / "train_hpo.csv"
VAL_HPO = DATA_PROCESSED / "val_hpo.csv"
HPO_DIR = RESULTS / "hpo"


def _balanced_levels(levels: list, n: int, rng: np.random.Generator) -> list:
    """Return a shuffled length-n list with near-equal level frequencies."""
    base = n // len(levels)
    remainder = n % len(levels)
    values = levels * base + list(rng.choice(levels, size=remainder, replace=False))
    rng.shuffle(values)
    return values


def generate_trials(n_random: int = 15, seed: int = 123) -> list[dict]:
    """Generate a balanced random-search design plus the starter-kit baseline."""
    rng = np.random.default_rng(seed)
    lrs = _balanced_levels(LEARNING_RATES, n_random, rng)
    batches = _balanced_levels(EFFECTIVE_BATCHES, n_random, rng)
    epochs = _balanced_levels(EPOCHS, n_random, rng)
    decays = _balanced_levels(WEIGHT_DECAYS, n_random, rng)
    dropouts = _balanced_levels(DROPOUTS, n_random, rng)

    overrides = []
    seen = set()
    for index in range(n_random):
        # Resample duplicate combinations while keeping the marginal balance.
        for _ in range(100):
            combo = (
                float(lrs[index]),
                int(batches[index]),
                int(epochs[index]),
                float(decays[index]),
                float(dropouts[index]),
            )
            if combo not in seen:
                break
            lrs[index] = float(rng.choice(LEARNING_RATES))
            batches[index] = int(rng.choice(EFFECTIVE_BATCHES))
            epochs[index] = int(rng.choice(EPOCHS))
            decays[index] = float(rng.choice(WEIGHT_DECAYS))
            dropouts[index] = float(rng.choice(DROPOUTS))
        seen.add(combo)
        per_device = min(16, combo[1])
        overrides.append(
            {
                "learning_rate": combo[0],
                "per_device_train_batch_size": per_device,
                "gradient_accumulation_steps": combo[1] // per_device,
                "num_train_epochs": combo[2],
                "weight_decay": combo[3],
                "dropout": combo[4],
                "effective_batch_size": combo[1],
            }
        )

    baseline = {
        "learning_rate": 5e-5,
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3,
        "weight_decay": 1e-5,
        "dropout": 0.1,
        "effective_batch_size": 64,
    }
    return [baseline] + overrides


def run_trial(trial_index: int, overrides: dict) -> dict:
    trial_name = f"trial_{trial_index:02d}"
    trial_dir = HPO_DIR / trial_name
    trial_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(
        {
            "run_name": f"hpo_{trial_name}",
            **overrides,
        }
    )
    config_path = trial_dir / "config.json"
    save_json(config, config_path)
    log_path = trial_dir / "train.log"

    command = [
        sys.executable,
        "-m",
        "src.train",
        "--config",
        str(config_path),
        "--train-csv",
        str(TRAIN_HPO),
        "--val-csv",
        str(VAL_HPO),
        "--train-reference",
        str(TRAIN_REFERENCE),
        "--dev-csv",
        str(DEV_CSV),
        "--dev-reference",
        str(DEV_REFERENCE),
        "--output-dir",
        str(trial_dir),
    ]
    print(f"[{trial_name}] lr={config['learning_rate']} "
          f"batch={config['effective_batch_size']} epochs={config['num_train_epochs']} "
          f"wd={config['weight_decay']} dropout={config['dropout']}", flush=True)
    started = time.time()
    status, error = "ok", ""
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=3600,
            )
    except subprocess.CalledProcessError as exc:
        status = "failed"
        error = f"exit code {exc.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        error = "trial exceeded 3600 s"

    duration = round(time.time() - started, 1)
    row = {
        "trial": trial_index,
        "trial_name": trial_name,
        "learning_rate": config["learning_rate"],
        "effective_batch_size": config["effective_batch_size"],
        "per_device_batch_size": config["per_device_train_batch_size"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "num_train_epochs": config["num_train_epochs"],
        "weight_decay": config["weight_decay"],
        "dropout": config["dropout"],
        "status": status,
        "error": error,
        "runtime_seconds": duration,
        "output_dir": str(trial_dir),
    }
    metrics_path = trial_dir / "metrics.json"
    if status == "ok" and metrics_path.exists():
        metrics = read_json(metrics_path)
        val = metrics.get("val_final") or {}
        dev = metrics.get("dev_final") or {}
        row.update(
            {
                "val_weighted_f1": val.get("weighted_f1"),
                "val_soft_cons": val.get("soft_cons"),
                "val_hard_cons": val.get("hard_cons"),
                "val_macro_f1": (val.get("classification") or {}).get("macro_f1"),
                "val_accuracy": (val.get("classification") or {}).get("accuracy"),
                # Dev metrics are post-hoc diagnostics only; selection uses val.
                "dev_weighted_f1": dev.get("weighted_f1"),
                "dev_soft_cons": dev.get("soft_cons"),
                "dev_hard_cons": dev.get("hard_cons"),
                "peak_gpu_memory_gb": metrics.get("peak_gpu_memory_gb"),
            }
        )
        print(
            f"[{trial_name}] val_f1={row['val_weighted_f1']:.4f} "
            f"soft={row['val_soft_cons']:.4f} hard={row['val_hard_cons']:.4f} "
            f"| dev_f1={row['dev_weighted_f1']:.4f} "
            f"({duration:.0f}s)",
            flush=True,
        )
    else:
        print(f"[{trial_name}] {status}: {error}", flush=True)
    return row


def select_best(trials: pd.DataFrame) -> dict:
    valid = trials[trials["status"] == "ok"].copy()
    if valid.empty:
        raise RuntimeError("All HPO trials failed.")
    valid = valid.sort_values(
        ["val_weighted_f1", "val_hard_cons", "val_soft_cons"],
        ascending=[False, False, False],
    )
    best_row = valid.iloc[0]
    best_config = build_config(
        {
            "run_name": "optimized",
            "learning_rate": float(best_row["learning_rate"]),
            "per_device_train_batch_size": int(best_row["per_device_batch_size"]),
            "gradient_accumulation_steps": int(best_row["gradient_accumulation_steps"]),
            "num_train_epochs": int(best_row["num_train_epochs"]),
            "weight_decay": float(best_row["weight_decay"]),
            "dropout": float(best_row["dropout"]),
        }
    )
    return {
        "selection_metric": "val_weighted_f1 (tie-break: val_hard_cons, val_soft_cons)",
        "best_trial": int(best_row["trial"]),
        "best_val_weighted_f1": float(best_row["val_weighted_f1"]),
        "best_val_soft_cons": float(best_row["val_soft_cons"]),
        "best_val_hard_cons": float(best_row["val_hard_cons"]),
        "config": best_config,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-random", type=int, default=15)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed trial metrics instead of rerunning them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_HPO.exists() or not VAL_HPO.exists():
        raise FileNotFoundError(
            "Run `python -m src.prepare_data` before starting the HPO search."
        )

    trials = generate_trials(args.n_random, args.seed)
    rows = []
    for trial_index, overrides in enumerate(trials):
        metrics_path = HPO_DIR / f"trial_{trial_index:02d}" / "metrics.json"
        if args.resume and metrics_path.exists():
            print(f"[trial_{trial_index:02d}] cached", flush=True)
            # Rebuild the row from the cached metrics without rerunning.
            trial_dir = HPO_DIR / f"trial_{trial_index:02d}"
            config = read_json(trial_dir / "config.json")
            metrics = read_json(metrics_path)
            val = metrics.get("val_final") or {}
            dev = metrics.get("dev_final") or {}
            rows.append(
                {
                    "trial": trial_index,
                    "trial_name": f"trial_{trial_index:02d}",
                    "learning_rate": config["learning_rate"],
                    "effective_batch_size": config["effective_batch_size"],
                    "per_device_batch_size": config["per_device_train_batch_size"],
                    "gradient_accumulation_steps": config["gradient_accumulation_steps"],
                    "num_train_epochs": config["num_train_epochs"],
                    "weight_decay": config["weight_decay"],
                    "dropout": config["dropout"],
                    "status": "ok",
                    "error": "",
                    "runtime_seconds": metrics.get("runtime_seconds"),
                    "output_dir": str(trial_dir),
                    "val_weighted_f1": val.get("weighted_f1"),
                    "val_soft_cons": val.get("soft_cons"),
                    "val_hard_cons": val.get("hard_cons"),
                    "val_macro_f1": (val.get("classification") or {}).get("macro_f1"),
                    "val_accuracy": (val.get("classification") or {}).get("accuracy"),
                    "dev_weighted_f1": dev.get("weighted_f1"),
                    "dev_soft_cons": dev.get("soft_cons"),
                    "dev_hard_cons": dev.get("hard_cons"),
                    "peak_gpu_memory_gb": metrics.get("peak_gpu_memory_gb"),
                }
            )
            continue
        rows.append(run_trial(trial_index, overrides))
        pd.DataFrame(rows).to_csv(HPO_DIR / "trials.csv", index=False)

    trials_frame = pd.DataFrame(rows)
    # Keep the requested column order first for readability.
    front = [
        "trial", "learning_rate", "effective_batch_size", "num_train_epochs",
        "weight_decay", "dropout", "val_weighted_f1", "val_soft_cons",
        "val_hard_cons", "val_macro_f1", "val_accuracy", "dev_weighted_f1",
        "dev_soft_cons", "dev_hard_cons", "runtime_seconds",
        "peak_gpu_memory_gb", "status", "error", "trial_name",
        "per_device_batch_size", "gradient_accumulation_steps", "output_dir",
    ]
    trials_frame = trials_frame[[c for c in front if c in trials_frame.columns]]
    trials_frame = trials_frame.sort_values("trial")
    trials_frame.to_csv(HPO_DIR / "trials.csv", index=False)

    best = select_best(trials_frame)
    best["n_trials"] = len(trials_frame)
    best["n_successful"] = int((trials_frame["status"] == "ok").sum())
    save_json(best, HPO_DIR / "best_config.json")
    save_json(
        {
            "n_trials": len(trials_frame),
            "n_successful": best["n_successful"],
            "selection_metric": best["selection_metric"],
            "best_trial": best["best_trial"],
            "best_config": best["config"],
        },
        HPO_DIR / "hpo_summary.json",
    )
    print("\nBest trial:")
    print(
        trials_frame[trials_frame["trial"] == best["best_trial"]][
            [
                "trial", "learning_rate", "effective_batch_size", "num_train_epochs",
                "weight_decay", "dropout", "val_weighted_f1", "val_soft_cons",
                "val_hard_cons",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
