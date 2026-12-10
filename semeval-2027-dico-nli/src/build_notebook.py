"""Build the executed-report notebook from the saved experiment artifacts.

This script is intentionally run *after* the baseline, HPO and optimized runs.
It embeds the actual numbers in the narrative cells and leaves the analysis
cells to load tables/figures from disk, so the notebook remains reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

from .common import (
    DATA_PROCESSED,
    DEV_CSV,
    FIGURES,
    LABELS,
    MODEL_NAME,
    RESULTS,
    TRAIN_CSV,
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_dict(payload: dict) -> dict:
    report = payload["dev_final"]
    return {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "macro_f1": report["classification"]["macro_f1"],
        "accuracy": report["classification"]["accuracy"],
    }


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def fmt_lr(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-")


def main() -> None:
    baseline = read_json(RESULTS / "baseline" / "metrics.json")
    baseline_metrics = metric_dict(baseline)
    baseline_config = baseline["config"]

    optimized_path = RESULTS / "optimized" / "metrics.json"
    optimized = read_json(optimized_path) if optimized_path.exists() else None
    optimized_metrics = metric_dict(optimized) if optimized else None
    optimized_config = optimized["config"] if optimized else None

    trials_path = RESULTS / "hpo" / "trials.csv"
    trials = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame()
    best_trial = None
    if not trials.empty:
        valid = trials[trials["status"] == "ok"]
        best_trial = valid.sort_values(
            ["val_weighted_f1", "val_hard_cons", "val_soft_cons"],
            ascending=False,
        ).iloc[0]

    def fmt(value, digits=4):
        return "TBD" if value is None else f"{value:.{digits}f}"

    baseline_line = (
        f"**Baseline:** Weighted F1 **{fmt(baseline_metrics['weighted_f1'])}**, "
        f"SoftCons **{fmt(baseline_metrics['soft_cons'])}**, "
        f"HardCons **{fmt(baseline_metrics['hard_cons'])}**."
    )

    if optimized_metrics:
        optimized_line = (
            f"**Optimized:** Weighted F1 **{fmt(optimized_metrics['weighted_f1'])}**, "
            f"SoftCons **{fmt(optimized_metrics['soft_cons'])}**, "
            f"HardCons **{fmt(optimized_metrics['hard_cons'])}**."
        )
        delta_line = (
            f"Relative to the baseline, the optimized model changes Weighted F1 by "
            f"**{optimized_metrics['weighted_f1'] - baseline_metrics['weighted_f1']:+.4f}**, "
            f"SoftCons by **{optimized_metrics['soft_cons'] - baseline_metrics['soft_cons']:+.4f}**, "
            f"and HardCons by **{optimized_metrics['hard_cons'] - baseline_metrics['hard_cons']:+.4f}**."
        )
    else:
        optimized_line = "**Optimized:** TBD."
        delta_line = "The optimized run has not been completed yet."

    if best_trial is not None:
        best_trial_line = (
            f"Trial **T{int(best_trial['trial']):02d}** was selected with "
            f"validation Weighted F1 **{best_trial['val_weighted_f1']:.4f}**, "
            f"SoftCons **{best_trial['val_soft_cons']:.4f}**, and "
            f"HardCons **{best_trial['val_hard_cons']:.4f}**. Its configuration is "
            f"`lr={fmt_lr(best_trial['learning_rate'])}`, "
            f"`batch={int(best_trial['effective_batch_size'])}`, "
            f"`epochs={int(best_trial['num_train_epochs'])}`, "
            f"`weight_decay={best_trial['weight_decay']:g}`, "
            f"`dropout={best_trial['dropout']:g}`."
        )
    else:
        best_trial_line = "The HPO results are not available yet."

    cells = []

    cells.append(
        md(
            f"""
# ModernBERT-base for DiCo-NLI Track 1 (English)

**Task:** SemEval-2027 Task 2 — Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)  
**Track:** 1 — English  
**Model:** [`{MODEL_NAME}`](https://huggingface.co/answerdotai/ModernBERT-base)  
**Classes:** `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER`

This notebook reports the complete experiment: data audit, baseline, hyperparameter
optimization, final comparison, confusion matrices, and error analysis. The model
sees **only the two input texts**; identifiers are joined back after inference for
scoring and analysis.

{baseline_line}  
{optimized_line}
"""
        )
    )

    cells.append(
        code(
            """
from pathlib import Path
import json, os, sys, warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
from transformers import AutoTokenizer, logging as hf_logging
hf_logging.set_verbosity_error()

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.common import (
    TRAIN_CSV, DEV_CSV, DATA_PROCESSED, RESULTS, FIGURES, MODELS,
    LABELS, MODEL_NAME, DEV_REFERENCE,
)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)
print("Project root:", ROOT)
"""
        )
    )

    cells.append(
        md(
            """
## 1. Task and methodological constraints

The task requires a four-way label for every ordered phrase pair.  Swapping the
two phrases reverses `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` while
`EQUIVALENCE` stays unchanged.  `NEGATIVE_OTHER` covers all remaining relations.

The experiments respect the project constraints:

- only `text1` and `text2` are tokenized;
- `instance_id`, `pair_id` and `reverse_pair_id` are never used as features;
- no consistency loss, pair-level feature, or post-hoc label-reversal rule is used;
- the official dev set is untouched during hyperparameter selection.
"""
        )
    )

    cells.append(
        md(
            """
## 2. Data audit

The official Track 1 release contains 3,042 training instances and 660 development
instances.  Reversible labels come in reciprocal pairs; `NEGATIVE_OTHER` items are
singletons without a reverse counterpart.  The text is short: the longest training
pair is 29 tokens including special tokens, so a maximum length of 32 introduces
no truncation.
"""
        )
    )

    cells.append(
        code(
            """
train = pd.read_csv(TRAIN_CSV)
dev = pd.read_csv(DEV_CSV)

summary = pd.DataFrame({
    "split": ["train", "dev"],
    "instances": [len(train), len(dev)],
    "source_pairs": [train.pair_id.nunique(), dev.pair_id.nunique()],
    "reversible_pairs": [
        train[train.label.isin(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])].pair_id.nunique(),
        dev[dev.label.isin(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])].pair_id.nunique(),
    ],
    "negative_singletons": [
        int((train.label == "NEGATIVE_OTHER").sum()),
        int((dev.label == "NEGATIVE_OTHER").sum()),
    ],
})
display(summary)

label_table = pd.concat(
    [train.label.value_counts().rename("train"), dev.label.value_counts().rename("dev")],
    axis=1,
).loc[list(LABELS)]
display(label_table)

text_lengths = pd.DataFrame({
    "split": ["train", "dev"],
    "max_words": [
        max(train.text1.str.split().str.len().max(), train.text2.str.split().str.len().max()),
        max(dev.text1.str.split().str.len().max(), dev.text2.str.split().str.len().max()),
    ],
    "mean_words": [
        (train.text1.str.split().str.len().mean() + train.text2.str.split().str.len().mean()) / 2,
        (dev.text1.str.split().str.len().mean() + dev.text2.str.split().str.len().mean()) / 2,
    ],
})
display(text_lengths.round(2))
display(train[["text1", "text2", "label"]].head(8))
"""
        )
    )

    cells.append(
        md(
            """
## 3. Internal validation split for HPO

The official dev set is reserved for the final comparison.  Hyperparameters are
selected on a pair-disjoint split of the training set: every `pair_id` goes
entirely to train or validation, so a pair and its reversed counterpart cannot
leak across the boundary.  The split is stratified over equivalence,
directional, and negative source-pair types.
"""
        )
    )

    cells.append(
        code(
            """
hpo_train = pd.read_csv(DATA_PROCESSED / "train_hpo.csv")
hpo_val = pd.read_csv(DATA_PROCESSED / "val_hpo.csv")

split_summary = pd.DataFrame({
    "subset": ["HPO train (85%)", "HPO validation (15%)"],
    "instances": [len(hpo_train), len(hpo_val)],
    "pairs": [hpo_train.pair_id.nunique(), hpo_val.pair_id.nunique()],
})
display(split_summary)
combined = pd.concat(
    [hpo_train.assign(split="train"), hpo_val.assign(split="val")],
    ignore_index=True,
)
display(pd.crosstab(combined["split"], combined["label"]).loc[:, list(LABELS)])
print("Pair overlap:", len(set(hpo_train.pair_id) & set(hpo_val.pair_id)))
"""
        )
    )

    cells.append(
        md(
            f"""
## 4. Model and baseline protocol

ModernBERT-base is a 22-layer, 768-hidden-size English encoder (149M parameters).
The two phrases are encoded as `[CLS] text1 [SEP] text2 [SEP]`; ModernBERT does
not use token-type IDs.  The `[CLS]` representation passes through the prediction
head, classifier dropout, and a four-way linear classifier.

The baseline follows the organizers' starter-kit recipe: learning rate `5e-5`,
effective batch size 64, three epochs, weight decay `1e-5`, and dropout `0.1`.
The model is trained with AdamW, a linear warmup/decay schedule, bfloat16
autocast, and gradient clipping at 1.0.  The effective batch is implemented as
16 examples per device with four gradient-accumulation steps to fit the 4 GB GPU.

**Baseline configuration**

| Parameter | Value |
|---|---|
| Learning rate | `{fmt_lr(baseline_config['learning_rate'])}` |
| Effective batch size | {baseline_config['effective_batch_size']} |
| Epochs | {baseline_config['num_train_epochs']} |
| Weight decay | `{baseline_config['weight_decay']:g}` |
| Dropout | `{baseline_config['dropout']:g}` |
| Max length | {baseline_config['max_length']} |
| Precision | {baseline_config['precision']} |
| Seed | {baseline_config['seed']} |
"""
        )
    )

    cells.append(
        code(
            """
baseline_payload = json.loads((RESULTS / "baseline" / "metrics.json").read_text())
baseline_report = baseline_payload["dev_final"]
baseline_history = pd.read_csv(RESULTS / "baseline" / "history.csv")

headline = pd.DataFrame([
    {"metric": "Weighted F1", "value": baseline_report["weighted_f1"]},
    {"metric": "SoftCons", "value": baseline_report["soft_cons"]},
    {"metric": "HardCons", "value": baseline_report["hard_cons"]},
    {"metric": "Macro F1", "value": baseline_report["classification"]["macro_f1"]},
    {"metric": "Accuracy", "value": baseline_report["classification"]["accuracy"]},
])
display(headline.round(4))
display(baseline_history[[
    "epoch", "train_loss", "dev_loss", "dev_weighted_f1",
    "dev_soft_cons", "dev_hard_cons",
]].round(4))

display(Image(filename=str(FIGURES / "baseline_curves.png")))
display(Image(filename=str(FIGURES / "baseline_confusion.png")))
"""
        )
    )

    cells.append(
        md(
            f"""
{baseline_line}  The baseline is already a competent classifier, but its weakest
class is `NEGATIVE_OTHER`: many semantically related but non-entailing pairs are
pulled toward `EQUIVALENCE` or a directional label.  The confusion matrix and the
error analysis in Section 8 quantify this.

The baseline is still improving at epoch 3, so the search includes four- and
five-epoch schedules.  In the event, the selected trial keeps three epochs but
uses a higher learning rate and a much smaller effective batch, which shows that
schedule length alone is not the limiting factor.
"""
        )
    )

    cells.append(
        md(
            """
## 5. Hyperparameter optimization

The search covers the five dimensions required by the project brief: learning
rate, effective batch size, epochs, weight decay, and classifier dropout.  A full
Cartesian product would require 1,440 runs, so we use a balanced random design:
eleven configurations with near-equal coverage of every level, plus the
starter-kit baseline as a twelfth trial.

Each trial trains on the 2,586-instance HPO train split and is scored on the
456-instance pair-disjoint validation split.  Selection uses validation Weighted
F1, with `HardCons` and `SoftCons` as tie-breakers.  Dev scores are logged for
diagnostics only; they are **not** used to select the configuration.

| Hyperparameter | Values |
|---|---|
| Learning rate | `1e-5`, `2e-5`, `3e-5`, `5e-5`, `7e-5`, `1e-4` |
| Effective batch size | 16, 32, 64 |
| Epochs | 2, 3, 4, 5 |
| Weight decay | `0`, `1e-5`, `1e-4`, `1e-3`, `1e-2` |
| Classifier dropout | `0`, `0.1`, `0.2`, `0.3` |
"""
        )
    )

    cells.append(
        code(
            """
trials = pd.read_csv(RESULTS / "hpo" / "trials.csv")
valid = trials[trials.status == "ok"].copy()
shown = valid[[
    "trial", "learning_rate", "effective_batch_size", "num_train_epochs",
    "weight_decay", "dropout", "val_weighted_f1", "val_soft_cons",
    "val_hard_cons", "dev_weighted_f1",
]].sort_values("val_weighted_f1", ascending=False).copy()
shown["learning_rate"] = shown["learning_rate"].map(lambda v: f"{v:.0e}".replace("e-0", "e-"))
display(shown.round(4))

best = valid.sort_values(
    ["val_weighted_f1", "val_hard_cons", "val_soft_cons"],
    ascending=False,
).iloc[0]
print("Selected trial:", int(best.trial))
print(best[[
    "learning_rate", "effective_batch_size", "num_train_epochs",
    "weight_decay", "dropout", "val_weighted_f1", "val_soft_cons", "val_hard_cons",
]].to_string())

display(Image(filename=str(FIGURES / "hpo_effects.png")))
display(Image(filename=str(FIGURES / "hpo_ranking.png")))
if (FIGURES / "hpo_val_vs_dev.png").exists():
    display(Image(filename=str(FIGURES / "hpo_val_vs_dev.png")))
"""
        )
    )

    cells.append(
        md(
            f"""
{best_trial_line}

The marginal-effect panel reports the mean validation Weighted F1 at each level
of each hyperparameter, with individual trials overlaid as dots.  Because the
design is balanced, these marginal means are a useful descriptive summary even
though the search is not a full factorial experiment.  The validation-vs-dev
scatter checks whether internal selection tracks held-out performance; it is a
diagnostic only, not a selection criterion.
"""
        )
    )

    cells.append(
        md(
            """
### 5.1 Optimization stability and warmup

The selected configuration combines a high learning rate with no classifier
dropout, which makes the first optimizer steps sensitive to batch order. A pilot
full-data run at the default 1% warmup failed to converge, so we ran a seed and
warmup sweep. The table and figure report **every** run, including the failures:
the outcome is bimodal, and the 10% warmup stabilisation is what makes the
pre-registered seed 42 converge. All searched hyperparameters stay fixed.
"""
        )
    )

    cells.append(
        code(
            """
stability = pd.read_csv(RESULTS / "stability_summary.csv")
display(stability.round(4))
display(Image(filename=str(FIGURES / "seed_stability.png")))
"""
        )
    )

    cells.append(
        md(
            """
The failures are not hidden: at 1% warmup only two of four seeds converge, and
one 10%-warmup seed still fails. The reported optimized score is therefore a draw
from a high-variance configuration, not a variance-controlled estimate. The
baseline control with the same 10% warmup isolates the contribution of the
warmup change from the contribution of the searched hyperparameters.
"""
        )
    )

    cells.append(
        md(
            f"""
## 6. Final optimized model

The selected configuration is retrained from scratch on the **full 3,042-instance
training set** for the chosen number of epochs.  The official dev set is then
evaluated once.  This keeps the before/after comparison honest: the baseline and
the optimized model see exactly the same training and evaluation data, and the
optimized configuration was chosen without dev labels.

**Optimized configuration**

| Parameter | Value |
|---|---|
| Learning rate | `{fmt_lr(optimized_config['learning_rate']) if optimized_config else 'TBD'}` |
| Effective batch size | {optimized_config['effective_batch_size'] if optimized_config else 'TBD'} |
| Epochs | {optimized_config['num_train_epochs'] if optimized_config else 'TBD'} |
| Weight decay | `{f"{optimized_config['weight_decay']:g}" if optimized_config else 'TBD'}` |
| Dropout | `{f"{optimized_config['dropout']:g}" if optimized_config else 'TBD'}` |
| Warmup ratio | `{f"{optimized_config['warmup_ratio']:g}" if optimized_config else 'TBD'}` |
| Max length | {optimized_config['max_length'] if optimized_config else 'TBD'} |
| Seed | {optimized_config['seed'] if optimized_config else 'TBD'} |
"""
        )
    )

    cells.append(
        code(
            """
optimized_payload = json.loads((RESULTS / "optimized" / "metrics.json").read_text())
optimized_report = optimized_payload["dev_final"]
optimized_history = pd.read_csv(RESULTS / "optimized" / "history.csv")

optimized_headline = pd.DataFrame([
    {"metric": "Weighted F1", "value": optimized_report["weighted_f1"]},
    {"metric": "SoftCons", "value": optimized_report["soft_cons"]},
    {"metric": "HardCons", "value": optimized_report["hard_cons"]},
    {"metric": "Macro F1", "value": optimized_report["classification"]["macro_f1"]},
    {"metric": "Accuracy", "value": optimized_report["classification"]["accuracy"]},
])
display(optimized_headline.round(4))
display(optimized_history[[
    "epoch", "train_loss", "dev_loss", "dev_weighted_f1",
    "dev_soft_cons", "dev_hard_cons",
]].round(4))

display(Image(filename=str(FIGURES / "optimized_curves.png")))
display(Image(filename=str(FIGURES / "optimized_confusion.png")))
"""
        )
    )

    cells.append(
        md(
            f"""
{optimized_line}  {delta_line}
"""
        )
    )

    cells.append(
        md(
            """
## 7. Before-and-after comparison

The table and figure below put the baseline and optimized models side by side on
the official dev set.  Weighted F1 measures item-level classification quality,
SoftCons measures directional self-consistency, and HardCons requires both
members of a reversible pair to be correct.
"""
        )
    )

    cells.append(
        code(
            """
comparison = pd.DataFrame([
    {"model": "Baseline", **{k: baseline_report[k] for k in ["weighted_f1", "soft_cons", "hard_cons"]},
     "macro_f1": baseline_report["classification"]["macro_f1"],
     "accuracy": baseline_report["classification"]["accuracy"]},
    {"model": "Optimized", **{k: optimized_report[k] for k in ["weighted_f1", "soft_cons", "hard_cons"]},
     "macro_f1": optimized_report["classification"]["macro_f1"],
     "accuracy": optimized_report["classification"]["accuracy"]},
]).set_index("model")

control_path = RESULTS / "baseline_warmup" / "metrics.json"
if control_path.exists():
    control = json.loads(control_path.read_text())["dev_final"]
    comparison.loc["Baseline (10% warmup control)"] = {
        "weighted_f1": control["weighted_f1"],
        "soft_cons": control["soft_cons"],
        "hard_cons": control["hard_cons"],
        "macro_f1": control["classification"]["macro_f1"],
        "accuracy": control["classification"]["accuracy"],
    }
    comparison = comparison.loc[["Baseline", "Baseline (10% warmup control)", "Optimized"]]

display(comparison.round(4))
display((comparison.loc["Optimized"] - comparison.loc["Baseline"]).rename("delta").round(4).to_frame())

display(Image(filename=str(FIGURES / "before_after_comparison.png")))
display(Image(filename=str(FIGURES / "before_after_curves.png")))
display(Image(filename=str(FIGURES / "per_label_f1.png")))
"""
        )
    )

    cells.append(
        md(
            """
The comparison separates three questions: did item-level accuracy improve
(Weighted F1), did the model become more stable under reversal (SoftCons), and
did it get both directions of a pair right more often (HardCons)?  A model can
improve one without the others, so all three are reported together.
"""
        )
    )

    cells.append(
        md(
            """
## 8. Confusion matrices and error analysis

The confusion matrix breaks errors down by gold and predicted label.  The error
analysis then separates **direction flips** (`FORWARD_ENTAILMENT` ↔
`BACKWARD_ENTAILMENT`), **negative/reversible confusion**, and
**equivalence/entailment confusion**.  Surface categories (negation, quantifier,
contrast, number/time, lexical overlap) are heuristic aids for reading the
examples, not model features.
"""
        )
    )

    cells.append(
        code(
            """
confusions = pd.read_csv(RESULTS / "error_analysis" / "confusion_pairs_all.csv")
for run in ["baseline", "optimized"]:
    subset = confusions[confusions.model == run]
    if len(subset):
        print(f"\\n{run.title()} — most frequent confusion pairs")
        display(subset.head(12).round(3))

for run in ["baseline", "optimized"]:
    path = RESULTS / "error_analysis" / f"{run}_errors.csv"
    if path.exists():
        frame = pd.read_csv(path)
        print(f"\\n{run.title()} — error types")
        display(frame.loc[~frame.correct, "error_type"].value_counts().to_frame("count"))
        print(f"{run.title()} — reversible-pair outcomes")
        pairs = pd.read_csv(RESULTS / "error_analysis" / f"{run}_pairs.csv")
        display(pairs.outcome.value_counts().to_frame("count"))

display(Image(filename=str(FIGURES / "error_types.png")))
display(Image(filename=str(FIGURES / "error_surface_categories.png")))
"""
        )
    )

    cells.append(
        code(
            """
for run in ["baseline", "optimized"]:
    path = RESULTS / "error_analysis" / f"{run}_errors.csv"
    if not path.exists():
        continue
    frame = pd.read_csv(path)
    errors = frame.loc[~frame.correct].sort_values("confidence", ascending=False)
    print(f"\\n{run.title()} — most confident errors")
    display(errors[[
        "text1", "text2", "label", "pred_label", "confidence", "error_type",
    ]].head(12).round(3))
"""
        )
    )

    cells.append(
        md(
            """
### Qualitative reading

The dominant baseline error is not a direction flip: only 15 of 193 dev errors
are direct `FORWARD_ENTAILMENT` ↔ `BACKWARD_ENTAILMENT` swaps.  The larger
problems are semantic boundaries:

- **Negative vs. reversible:** many `NEGATIVE_OTHER` items are near-paraphrases
  or thematically related phrases (`Opens` / `begins operation`, `performs` /
  `to do`, `in a fenced area` / `in a gated yard`).  The model over-predicts
  `EQUIVALENCE` because lexical and distributional similarity is high, even
  though the benchmark treats the relation as non-entailing.
- **Equivalence vs. entailment:** the model often collapses a specific/generic
  pair into `EQUIVALENCE` (`A white dog` / `A white animal`, `at the train
  station` / `at the station`).  This is exactly the fine-grained specificity
  distinction the benchmark is designed to test.
- **Direction flips** concentrate in quantity, number, and world-knowledge
  pairs (`13 Iraqi army recruits` / `23 Iraqi army recruits`, `Saudis` / `Saudi
  Women`), where the annotation direction can be subtle or the pair is
  genuinely ambiguous without context.
- **Pair-level structure:** the baseline gets both directions right for 195 of
  277 reversible pairs, exactly one direction for 30, is soft-consistent but
  wrong for 25, and inconsistent for 27.  The model is therefore mostly
  directionally stable; the remaining gap is largely semantic boundary
  precision rather than a collapse of the reversal rule.

The optimized model's error tables above show which of these patterns the HPO
run reduced.  The same qualitative categories are used for both models, so the
before/after comparison is like-for-like.

**What changed.** Dev errors fall from 193 to 144. Direction flips fall from 15
to 6, and equivalence/entailment confusions fall from 76 to 36. Negative/reversible
confusions stay at 102, but their composition shifts: fewer negative items are
mapped to a directional label, while more equivalence items are mapped to
`NEGATIVE_OTHER` (16 → 34). The optimized model is therefore more willing to
predict the negative class, which raises negative recall from 44.3% to 67.9% while
precision stays roughly flat (52.2% → 51.4%). The negative/equivalence boundary
remains the main open problem, but the optimized model no longer resolves it by
defaulting to `EQUIVALENCE`.
"""
        )
    )

    cells.append(
        md(
            """
## 9. Limitations and threats to validity

- **Small benchmark.** The training set has 3,042 instances and the internal
  validation split only 456; HPO selection is therefore noisy.
- **High-variance selected configuration.** The HPO winner combines a high
  learning rate with no classifier dropout. Its full-data outcome is bimodal: at
  1% warmup two of four seeds diverge, and at 10% warmup one of two seeds still
  fails. The headline model is the pre-registered seed 42 with the 10% warmup
  stabilisation. The +0.083 Weighted F1 is therefore a successful draw, not the
  configuration's expected value; Section 5.1 reports every run.
- **Single held-out estimate.** Dev has 660 instances and the headline comparison
  uses one run per model, so the deltas have non-trivial sampling variance even
  before seed variance is considered.
- **Dev untouched during selection.** This protects the before/after comparison
  but means the optimized result is a single held-out estimate.
- **Catch-all negative class.** `NEGATIVE_OTHER` mixes several non-reversible
  relations, which limits per-class precision and makes some errors inherently
  ambiguous.
- **Short phrases.** Many inputs lack sentence context, so world knowledge and
  annotation convention can dominate a small number of pairs.
- **Heuristic error categories.** Negation/quantifier/overlap labels are aids for
  qualitative reading, not a formal error taxonomy.
"""
        )
    )

    cells.append(
        code(
            """
import torch, transformers, sklearn
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__)
print("scikit-learn:", sklearn.__version__)

artifacts = [
    RESULTS / "baseline" / "metrics.json",
    RESULTS / "optimized" / "metrics.json",
    RESULTS / "hpo" / "trials.csv",
    MODELS / "modernbert-base-baseline",
    MODELS / "modernbert-base-optimized",
    RESULTS / "baseline" / "scores" / "scores.json",
    RESULTS / "optimized" / "scores" / "scores.json",
    FIGURES / "before_after_comparison.png",
]
for path in artifacts:
    print(("OK " if path.exists() else "MISSING "), path)
"""
        )
    )

    cells.append(
        md(
            f"""
## 10. Conclusion

The experiment fine-tunes ModernBERT-base on the English DiCo-NLI track and
compares a starter-kit baseline with a configuration selected by a balanced
12-trial hyperparameter search.  {baseline_line}  {optimized_line}

The main qualitative finding is that directional consistency is not the
bottleneck: the baseline is soft-consistent on roughly four fifths of reversible
pairs.  The harder problem is the fine-grained semantic boundary between
equivalence, directional entailment, and the catch-all negative class, where
lexically similar phrases are systematically over-merged.  Hyperparameter
optimization reduces that over-merging: dev errors fall from 193 to 144,
direction flips from 15 to 6, and equivalence/entailment confusions from 76 to
36.  The negative class remains the weakest, gaining recall but not precision.

The gain is not a warmup artefact: the baseline recipe retrained with the same
10% warmup reaches 0.6864, slightly below its original 0.7036.  The selected
high-learning-rate/no-dropout configuration is, however, optimization-unstable
(Section 5.1), so the headline optimized score is a successful draw from a
high-variance setting rather than a robust expected value.  Stability-aware
selection, or a more conservative learning rate, is the first direction for
future work.

All predictions are produced from the two input texts alone, with no identifier
features, pair-level leakage, or reversal shortcuts.
"""
        )
    )

    notebook = nbf.v4.new_notebook(cells=cells)
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "ModernBERT DiCo-NLI",
            "language": "python",
            "name": "modernbert-dico",
        },
        "language_info": {"name": "python", "version": "3.14"},
    }
    output = Path("notebooks/ModernBERT_Track1.ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
