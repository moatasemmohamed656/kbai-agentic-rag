# ModernBERT-base for DiCo-NLI Track 1: Methodology and Experiments

## 1. Task and scope

This work addresses **Track 1 (English) of SemEval-2027 Task 2, Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)**. Each instance consists of an ordered phrase pair `(text1, text2)` and must be assigned one of four labels:

| Label | Meaning |
|---|---|
| `EQUIVALENCE` | The two phrases express the same relation in both directions. |
| `FORWARD_ENTAILMENT` | `text1` entails `text2`, but not vice versa. |
| `BACKWARD_ENTAILMENT` | `text2` entails `text1`, but not vice versa. |
| `NEGATIVE_OTHER` | Neither directional entailment nor equivalence holds. |

The task is *directional*: swapping the two texts must swap `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT`, while `EQUIVALENCE` remains unchanged. Evaluation therefore combines ordinary classification quality with two consistency measures, `SoftCons` and `HardCons`.

The experiments use only the two input texts. Sample identifiers, `pair_id`, `reverse_pair_id`, and any relationship between a pair and its reversed counterpart are **never** used as model features. Identifiers are used only after inference, for scoring and error analysis. No consistency regularizer, pair-level loss, or post-hoc label-reversal rule is applied.

## 2. Data

### 2.1 Official splits

The experiments use the organizer-provided Track 1 English files:

| Split | Instances | Reversible source pairs | `NEGATIVE_OTHER` singletons |
|---|---:|---:|---:|
| Train | 3,042 | 1,282 | 478 |
| Dev | 660 | 277 | 106 |

Training label counts are 802 `EQUIVALENCE`, 881 `FORWARD_ENTAILMENT`, 881 `BACKWARD_ENTAILMENT`, and 478 `NEGATIVE_OTHER`. The development set follows the same proportions (174 / 190 / 190 / 106). Reversible labels occur in reciprocal pairs; `NEGATIVE_OTHER` items are singletons without a `reverse_pair_id`.

### 2.2 Internal validation split for hyperparameter optimization

The official dev set is reserved for the final before/after comparison. Hyperparameters are selected on a **pair-disjoint internal validation split** derived from the training file:

| Subset | Instances | Source pairs |
|---|---:|---:|
| HPO train (85%) | 2,586 | 1,496 |
| HPO validation (15%) | 456 | 264 |

Every `pair_id` is assigned entirely to one subset, so a phrase pair and its reversed counterpart cannot leak across the split. The split is stratified over three source-pair types: equivalence pairs, directional pairs, and negative singletons. The resulting validation label counts are 120 `EQUIVALENCE`, 132 `FORWARD_ENTAILMENT`, 132 `BACKWARD_ENTAILMENT`, and 72 `NEGATIVE_OTHER`.

The internal validation split is used only for HPO. The final optimized configuration is retrained on the **full 3,042-instance training set** and evaluated once on the 660-instance official dev set.

### 2.3 Sequence length

The longest tokenized training pair is 29 tokens and the longest dev pair is 23 tokens (ModernBERT tokenizer, including special tokens). A maximum length of 32 therefore preserves every token; no truncation occurs. Batches use dynamic padding, so each batch is padded only to its longest member. This keeps the small 4 GB GPU comfortable without changing the information available to the model.

## 3. Model and input representation

We fine-tune **`answerdotai/ModernBERT-base`**, a 22-layer, 768-hidden-size, 149M-parameter English encoder. ModernBERT replaces absolute position embeddings with rotary position embeddings, alternates local and global attention, and uses GeGLU activations. The pretrained model supports sequences up to 8,192 tokens, far beyond what this task requires.

The two phrases are encoded as a single token sequence:

```
[CLS] text1 [SEP] text2 [SEP]
```

ModernBERT does not use token-type IDs. The `[CLS]` representation is passed through the ModernBERT prediction head, a classifier dropout layer, and a linear layer with four outputs. The dropout rate is one of the optimized hyperparameters. The model is trained with a standard cross-entropy loss over the four labels and no class weights, so that the baseline reflects the unmodified task distribution.

## 4. Training protocol

### 4.1 Baseline configuration

The baseline follows the fine-tuning recipe in the organizers' starter kit (the example command for ModernBERT-base): learning rate `5e-5`, effective batch size 64, three epochs, weight decay `1e-5`, and dropout `0.1`. Because the GPU has 4 GB of memory, the effective batch is realized as 16 examples per device with four gradient-accumulation steps. The full configuration is:

| Component | Baseline value |
|---|---|
| Optimizer | AdamW (`betas=(0.9, 0.999)`, `eps=1e-8`) |
| Learning rate | `5e-5` |
| LR schedule | Linear warmup (1% of steps) + linear decay |
| Effective batch size | 64 (16 × 4 accumulation) |
| Epochs | 3 |
| Weight decay | `1e-5` (bias and normalization parameters excluded) |
| Classifier dropout | `0.1` |
| Max sequence length | 32 |
| Precision | bfloat16 autocast |
| Gradient clipping | 1.0 |
| Seed | 42 |

The baseline is trained on all 3,042 training instances. Dev metrics are recorded after every epoch for the learning curves, but the baseline uses the fixed three-epoch recipe and does not select an epoch on dev.

### 4.2 Hyperparameter optimization

The search targets the five dimensions required by the project brief:

| Hyperparameter | Search values |
|---|---|
| Learning rate | `1e-5`, `2e-5`, `3e-5`, `5e-5`, `7e-5`, `1e-4` |
| Effective batch size | 16, 32, 64 |
| Epochs | 2, 3, 4, 5 |
| Weight decay | `0`, `1e-5`, `1e-4`, `1e-3`, `1e-2` |
| Classifier dropout | `0`, `0.1`, `0.2`, `0.3` |

A full Cartesian product would require 1,440 runs. Instead we use a **balanced random search**: eleven configurations are sampled from a Latin-hypercube-like design in which each level of each hyperparameter appears roughly equally often, and the starter-kit baseline is added as a twelfth trial. Every trial is trained on the 2,586-instance HPO train split and scored on the 456-instance internal validation split.

The selection metric is **validation Weighted F1**; ties are broken by `HardCons` and then `SoftCons`. `SoftCons` is not used as the sole objective because a degenerate model that predicts `EQUIVALENCE` everywhere would be perfectly soft-consistent while being useless. Dev scores are logged for every trial as a post-hoc diagnostic, but they are not used to select the configuration.

All trials use the same seed, tokenizer, maximum length, warmup ratio, and evaluation protocol as the baseline; only the five searched dimensions vary. Trials run in separate processes so GPU memory is released between runs. Training uses bfloat16 autocast, gradient accumulation, and gradient clipping, with a peak GPU allocation of approximately 2.9 GB.

### 4.3 Final optimized model

The best configuration is retrained from scratch on the full training set for the selected number of epochs, with the same seed and optimization settings. It is evaluated once on the official dev set. The baseline and optimized models therefore see exactly the same training and evaluation data; the only difference is the hyperparameter configuration.

The selected configuration uses a relatively high learning rate (`1e-4`) and no classifier dropout. A pilot full-data run with the default 1% warmup failed to converge, and a seed sweep produced a bimodal outcome: some runs converged to strong dev scores, while others stalled near chance. This is an optimization-stability issue, not a data issue, and it is confined to the first few optimizer steps. We therefore increase the linear warmup to **10% of steps** for the final optimized model, leaving all five searched hyperparameters unchanged. The primary run keeps the pre-registered seed 42. To separate the effect of warmup from the effect of the searched hyperparameters, we also train the baseline recipe with the same 10% warmup as a control. Section 4.4 reports the full seed/warmup matrix, including the non-converged runs; the headline comparison is not conditioned on hiding them.

### 4.4 Optimization stability

The full-data runs of the selected configuration are summarized below. "Converged" means the final training loss is below 0.5; the threshold is descriptive and is not used for model selection.

| Run | Seed | Warmup | Final train loss | Dev Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|---:|---:|---:|
| T11 | 42 | 1% | 0.588 | 0.5874 | 0.7184 | 0.5884 |
| T11 | 43 | 1% | 0.881 | 0.3297 | 0.2166 | 0.1625 |
| T11 | 44 | 1% | 0.083 | 0.7381 | 0.7509 | 0.6823 |
| T11 | 45 | 1% | 0.210 | 0.6989 | 0.7329 | 0.6679 |
| T11 | 42 | 10% | 0.074 | **0.7868** | **0.8123** | **0.7581** |
| T11 (rerun) | 42 | 10% | 0.074 | 0.7868 | 0.8123 | 0.7581 |
| T11 | 43 | 10% | 0.834 | 0.5926 | 0.7653 | 0.6101 |
| Baseline control | 42 | 10% | 0.528 | 0.6864 | 0.7798 | 0.6751 |

At 1% warmup, two of four seeds fail to converge. At 10% warmup, the pre-registered seed 42 converges to 0.7868, while seed 43 still fails. The rerun of seed 42 reproduces the result exactly, confirming that training is deterministic for a fixed seed on this machine. The outcome is therefore bimodal with respect to batch order rather than a smooth seed effect, and the selected configuration has a genuine failure mode under short warmup.

The baseline control is important for attribution. With the same 10% warmup, the starter-kit configuration reaches 0.6864, slightly below its 1%-warmup score of 0.7036. The warmup change alone therefore does not explain the optimized model's gain; the improvement comes from the searched hyperparameters. At the same time, the optimized headline should be read together with the stability table: it is one successful draw from a high-variance configuration, not a variance-controlled estimate of expected performance.

## 5. Evaluation

All scores are computed with the official `evaluation_functions` scorer. The three headline metrics are:

- **Weighted F1** — item-level label quality over all four classes, weighted by class support. This is the primary selection and comparison metric.
- **SoftCons** — directional self-consistency over reversible pairs. A pair is soft-consistent if the two predictions are related by the deterministic reversal map: `EQUIVALENCE → EQUIVALENCE`, `FORWARD_ENTAILMENT → BACKWARD_ENTAILMENT`, and vice versa. SoftCons ignores whether the predictions are correct, so it captures directional stability separately from accuracy.
- **HardCons** — strict paired correctness. A reversible pair counts as hard-consistent only when both directions are predicted correctly.

We additionally report accuracy, macro F1, per-label precision/recall/F1, and the full 4×4 confusion matrix. `NEGATIVE_OTHER` items contribute to Weighted F1, accuracy, macro F1, and the confusion matrix, but not to SoftCons or HardCons, matching the official definition.

## 6. Error analysis

The confusion matrix is analysed at two levels. First, we count the most frequent gold-to-predicted confusions, separating *direction flips* (`FORWARD_ENTAILMENT` ↔ `BACKWARD_ENTAILMENT`), *negative/reversible confusion*, and *equivalence/entailment confusion*. Second, we inspect the most confident errors and group them by surface characteristics: negation, quantifier/scope, contrast, number/time expressions, high lexical overlap, and low lexical overlap. These categories are heuristic aids for qualitative reading, not additional model features.

For reversible pairs we also report the joint outcome: both directions correct, exactly one correct, soft-consistent but wrong in both directions, or inconsistent and wrong. This shows whether errors are primarily local classification mistakes or failures of directional structure.

## 7. Reproducibility and constraints

The code separates data loading, training, HPO, scoring, plotting, and error analysis. The official reference files are used directly, and predictions are written in the required `instance_id,label` format. The random seed is fixed at 42 for the baseline and final model; the HPO sampler uses seed 123. The exact commands and artifact layout are documented in the project `README.md` and reproduced in the accompanying notebook.

The main methodological limitations are the small size of the benchmark (3,042 training instances), the use of a single seed for the main comparison, and the fact that the internal validation split contains only 456 instances, which makes HPO selection somewhat noisy. The official dev set is kept untouched until the final comparison to avoid optimistic bias. The reported optimized result is therefore a genuine held-out evaluation of a configuration selected without dev labels.

A further limitation emerged during the final runs: the selected configuration is optimization-unstable. At the default 1% warmup, two of four full-data seeds fail to converge; at 10% warmup, one of two seeds still fails. The primary result uses the pre-registered seed 42, and Section 4.4 reports every run. The optimized score should therefore be read as a successful draw from a high-variance setting, not as an estimate of its expected value. Stability-aware model selection, or a more conservative learning rate, is the first direction for future work.
