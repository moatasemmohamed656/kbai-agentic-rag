"""Extract the selected HPO configuration for the final full-data run."""

from __future__ import annotations

from .common import RESULTS, read_json, save_json


def main() -> None:
    payload = read_json(RESULTS / "hpo" / "best_config.json")
    config = dict(payload["config"])
    config["run_name"] = "optimized"
    save_json(config, RESULTS / "optimized_config.json")
    print("Selected trial:", payload.get("best_trial"))
    print("Validation Weighted F1:", payload.get("best_val_weighted_f1"))
    print("Configuration:")
    for key in (
        "learning_rate",
        "effective_batch_size",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "weight_decay",
        "dropout",
        "max_length",
        "seed",
    ):
        print(f"  {key}: {config[key]}")


if __name__ == "__main__":
    main()
