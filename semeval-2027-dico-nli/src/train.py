"""Fine-tune ModernBERT-base for 4-way DiCo-NLI classification.

The script deliberately consumes only ``text1`` and ``text2`` as model inputs.
Identifiers are used afterwards, for scoring and bookkeeping only.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .common import (
    DEV_REFERENCE,
    ID2LABEL,
    LABELS,
    TRAIN_REFERENCE,
    build_config,
    ensure_dirs,
    read_json,
    resolve_device,
    save_json,
    set_seed,
)
from .data import PairDataset, load_labeled_csv, make_collate_fn
from .metrics import evaluate_predictions, flatten_report, load_gold_records


def build_model(config: dict):
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=len(LABELS),
        classifier_dropout=config["dropout"],
    )
    # Explicit for reproducibility across transformers versions.
    model.config.classifier_dropout = config["dropout"]
    model.config.num_labels = len(LABELS)
    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = {label: idx for idx, label in ID2LABEL.items()}
    return model


def build_optimizer(model, config: dict):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config["learning_rate"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )


@torch.no_grad()
def predict(model, loader, device, precision: str) -> dict:
    """Run inference and return labels, probabilities and per-row loss."""
    model.eval()
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    all_logits, all_labels, all_indices = [], [], []
    total_loss, seen = 0.0, 0

    for batch in loader:
        indices = batch["idx"]
        model_inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key in {"input_ids", "attention_mask", "labels"}
        }
        with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=device.type == "cuda"):
            outputs = model(**model_inputs)
        batch_size = model_inputs["labels"].size(0)
        total_loss += float(outputs.loss.detach().cpu()) * batch_size
        seen += batch_size
        all_logits.append(outputs.logits.detach().float().cpu())
        all_labels.append(model_inputs["labels"].detach().cpu())
        all_indices.append(indices)

    logits = torch.cat(all_logits)
    probabilities = torch.softmax(logits, dim=-1)
    return {
        "loss": total_loss / max(seen, 1),
        "labels": torch.cat(all_labels).numpy(),
        "pred_ids": probabilities.argmax(dim=-1).numpy(),
        "probabilities": probabilities.numpy(),
        "indices": torch.cat(all_indices).numpy(),
    }


def predictions_frame(df: pd.DataFrame, result: dict) -> pd.DataFrame:
    """Attach predictions and class probabilities to the original rows."""
    order = np.argsort(result["indices"])
    source = df.iloc[result["indices"][order]].reset_index(drop=True)
    probabilities = result["probabilities"][order]
    predicted = result["pred_ids"][order]

    frame = source.copy()
    frame["pred_label"] = [ID2LABEL[int(idx)] for idx in predicted]
    frame["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(LABELS):
        frame[f"prob_{label}"] = probabilities[:, index]
    return frame


def write_prediction_file(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[["instance_id", "pred_label"]].rename(
        columns={"pred_label": "label"}
    ).to_csv(path, index=False)


def run_experiment(
    config: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    dev_df: pd.DataFrame | None,
    train_reference: str | Path | None,
    dev_reference: str | Path | None,
    output_dir: str | Path,
    model_dir: str | Path | None = None,
    save_model: bool = False,
    eval_dev_each_epoch: bool = True,
) -> dict:
    ensure_dirs()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    device = resolve_device()

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_model(config).to(device)
    train_dataset = PairDataset(train_df, tokenizer, config["max_length"])
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        drop_last=False,
        generator=generator,
    )

    val_loader = None
    if val_df is not None and len(val_df) > 0:
        val_dataset = PairDataset(val_df, tokenizer, config["max_length"])
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["eval_batch_size"],
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=config["num_workers"],
            pin_memory=device.type == "cuda",
        )

    dev_loader = None
    if dev_df is not None and len(dev_df) > 0:
        dev_dataset = PairDataset(dev_df, tokenizer, config["max_length"])
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=config["eval_batch_size"],
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=config["num_workers"],
            pin_memory=device.type == "cuda",
        )

    gold_train = load_gold_records(train_reference) if train_reference else None
    gold_dev = load_gold_records(dev_reference) if dev_reference else None
    if val_loader is not None and gold_train is None:
        raise ValueError("A train reference is required to score the internal validation split.")
    if dev_loader is not None and gold_dev is None:
        raise ValueError("A dev reference is required to score the dev split.")

    optimizer = build_optimizer(model, config)
    steps_per_epoch = math.ceil(len(train_loader) / config["gradient_accumulation_steps"])
    total_steps = max(1, steps_per_epoch * config["num_train_epochs"])
    warmup_steps = max(1, int(round(total_steps * config["warmup_ratio"])))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    autocast_dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    use_autocast = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    history: list[dict] = []
    final_dev_frame = None
    final_dev_report = None
    final_val_report = None
    started = time.time()

    for epoch in range(1, config["num_train_epochs"] + 1):
        epoch_started = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss, seen = 0.0, 0
        last_learning_rate = scheduler.get_last_lr()[0]

        for step, batch in enumerate(train_loader):
            model_inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key in {"input_ids", "attention_mask", "labels"}
            }
            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=use_autocast):
                outputs = model(**model_inputs)
                loss = outputs.loss

            (loss / config["gradient_accumulation_steps"]).backward()
            batch_size = model_inputs["labels"].size(0)
            train_loss += float(loss.detach().cpu()) * batch_size
            seen += batch_size

            should_step = (
                (step + 1) % config["gradient_accumulation_steps"] == 0
                or (step + 1) == len(train_loader)
            )
            if should_step:
                clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                last_learning_rate = scheduler.get_last_lr()[0]

        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(seen, 1),
            "learning_rate": last_learning_rate,
            "epoch_seconds": round(time.time() - epoch_started, 2),
        }

        if val_loader is not None:
            result = predict(model, val_loader, device, config["precision"])
            frame = predictions_frame(val_df, result)
            report = evaluate_predictions(
                gold_train,
                frame["instance_id"].tolist(),
                frame["pred_label"].tolist(),
            )
            final_val_report = report
            row.update({f"val_{key}": value for key, value in flatten_report(report).items()})
            row["val_loss"] = result["loss"]

        if dev_loader is not None and (eval_dev_each_epoch or epoch == config["num_train_epochs"]):
            result = predict(model, dev_loader, device, config["precision"])
            frame = predictions_frame(dev_df, result)
            report = evaluate_predictions(
                gold_dev,
                frame["instance_id"].tolist(),
                frame["pred_label"].tolist(),
            )
            final_dev_frame = frame
            final_dev_report = report
            row.update({f"dev_{key}": value for key, value in flatten_report(report).items()})
            row["dev_loss"] = result["loss"]

        history.append(row)
        print(
            f"epoch {epoch}/{config['num_train_epochs']} "
            f"train_loss={row['train_loss']:.4f} "
            + (
                f"val_f1={row.get('val_weighted_f1', float('nan')):.4f} "
                f"val_hard={row.get('val_hard_cons', float('nan')):.4f} "
                if "val_weighted_f1" in row
                else ""
            )
            + (
                f"dev_f1={row.get('dev_weighted_f1', float('nan')):.4f} "
                f"dev_soft={row.get('dev_soft_cons', float('nan')):.4f} "
                f"dev_hard={row.get('dev_hard_cons', float('nan')):.4f}"
                if "dev_weighted_f1" in row
                else ""
            ),
            flush=True,
        )

    runtime = time.time() - started
    if final_dev_frame is not None:
        write_prediction_file(final_dev_frame, output_dir / "predictions_dev.csv")
        final_dev_frame.to_csv(output_dir / "predictions_dev_detailed.csv", index=False)
    if val_loader is not None and final_val_report is not None:
        # Recompute the final-epoch validation frame for persistence.
        result = predict(model, val_loader, device, config["precision"])
        val_frame = predictions_frame(val_df, result)
        val_frame.to_csv(output_dir / "predictions_val_detailed.csv", index=False)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "history.csv", index=False)

    metrics = {
        "config": config,
        "history": history,
        "val_final": final_val_report,
        "dev_final": final_dev_report,
        "runtime_seconds": round(runtime, 2),
        "peak_gpu_memory_gb": (
            round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if device.type == "cuda"
            else None
        ),
    }
    save_json(metrics, output_dir / "metrics.json")
    save_json(config, output_dir / "config.json")

    if save_model:
        if model_dir is None:
            raise ValueError("model_dir is required when save_model=True")
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        save_json(config, model_dir / "training_config.json")

    summary = {
        "run_name": config["run_name"],
        "config": config,
        "runtime_seconds": metrics["runtime_seconds"],
        "peak_gpu_memory_gb": metrics["peak_gpu_memory_gb"],
        "val_final": flatten_report(final_val_report) if final_val_report else None,
        "dev_final": flatten_report(final_dev_report) if final_dev_report else None,
        "output_dir": str(output_dir),
    }
    save_json(summary, output_dir / "summary.json")
    print("RESULT_JSON " + str(summary), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a JSON experiment config.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", default=None)
    parser.add_argument("--dev-csv", default=None)
    parser.add_argument("--train-reference", default=str(TRAIN_REFERENCE))
    parser.add_argument("--dev-reference", default=str(DEV_REFERENCE))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--eval-dev-each-epoch", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(read_json(args.config))
    train_df = load_labeled_csv(args.train_csv)
    val_df = load_labeled_csv(args.val_csv) if args.val_csv else None
    dev_df = load_labeled_csv(args.dev_csv) if args.dev_csv else None

    run_experiment(
        config=config,
        train_df=train_df,
        val_df=val_df,
        dev_df=dev_df,
        train_reference=args.train_reference if val_df is not None else None,
        dev_reference=args.dev_reference if dev_df is not None else None,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        save_model=args.save_model,
        eval_dev_each_epoch=args.eval_dev_each_epoch,
    )


if __name__ == "__main__":
    main()
