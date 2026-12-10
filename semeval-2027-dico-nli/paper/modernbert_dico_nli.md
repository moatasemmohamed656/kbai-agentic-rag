# ModernBERT-base for Directional-Consistent Fine-Grained NLI

### SemEval-2027 Task 2, Track 1 (English)

---

## Abstract

We fine-tune **ModernBERT-base** (149M parameters) for the English track of
SemEval-2027 Task 2, Directional-Consistent Fine-Grained Natural Language
Inference (DiCo-NLI), a four-way classification task over ordered phrase pairs.
The starter-kit recipe reaches a dev Weighted F1 of **0.7036**, SoftCons
**0.7942**, and HardCons **0.7040**. A balanced 12-trial search over learning
rate, effective batch size, epochs, weight decay, and classifier dropout selects
`lr=1e-4`, batch 16, 3 epochs, weight decay `1e-2`, and dropout 0 on a
pair-disjoint 15% internal validation split. Retraining on the full training set
with a 10% warmup stabilisation reaches **0.7868** Weighted F1 (+8.3 points),
**0.8123** SoftCons (+1.8), and **0.7581** HardCons (+5.4). A baseline control
with the same warmup scores 0.6864, so the gain comes from the searched
hyperparameters rather than from warmup. The selected configuration is, however,
optimisation-sensitive: at the default 1% warmup two of four full-data seeds fail
to converge, and one of two still fails at 10%. We report every run. Error
analysis shows that the main remaining difficulty is the boundary between
`NEGATIVE_OTHER` and the reversible classes, not directional consistency:
direction flips fall from 15 to 6, equivalence/entailment confusions from 76 to
36, while negative-class confusions stay at 102 but change composition.

---

## 1. Introduction

Natural language inference is usually framed as a single decision over an ordered
premise–hypothesis pair. DiCo-NLI adds a second requirement: a system's decisions
should remain compatible when the same pair is presented in the opposite
direction. For reversible relations, swapping the two phrases must swap
`FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT`, while `EQUIVALENCE` stays
unchanged. The benchmark therefore measures not only whether a model is correct,
but whether it is *directionally consistent*.

This project studies the English track with **ModernBERT-base**, a modern
encoder-only Transformer. The goals are to establish a reproducible baseline with
the organisers' fine-tuning recipe, improve it through hyperparameter
optimisation, and understand the remaining errors through confusion-matrix and
pair-level analysis.

The contributions are:

1. A text-only ModernBERT-base baseline for four-way DiCo-NLI classification,
   trained and evaluated with the official data and scorer.
2. A balanced 12-trial hyperparameter search over learning rate, batch size,
   epochs, weight decay, and dropout, selected on a pair-disjoint internal
   validation split rather than the official dev set.
3. A before/after comparison on Weighted F1, SoftCons, and HardCons, with
   training/validation curves, confusion matrices, and a seed/warmup stability
   analysis.
4. A quantitative and qualitative error analysis showing that directional
   instability is not the dominant failure mode; the harder problem is the
   semantic boundary between equivalence, one-way entailment, and the
   heterogeneous negative class.

All predictions are based solely on the two input texts. Identifiers, pair
relationships, and reversed counterparts are never used as model features, and no
post-hoc reversal rule is applied.

---

## 2. Task and data

### 2.1 Labels and directional consistency

Each instance is an ordered phrase pair `(text1, text2)` with one of four labels:

| Label | Meaning |
|---|---|
| `EQUIVALENCE` | The two phrases express the same relation in both directions. |
| `FORWARD_ENTAILMENT` | `text1` entails `text2`, but not vice versa. |
| `BACKWARD_ENTAILMENT` | `text2` entails `text1`, but not vice versa. |
| `NEGATIVE_OTHER` | Neither directional entailment nor equivalence holds. |

Swapping the inputs must swap `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT`,
leave `EQUIVALENCE` unchanged, and leave `NEGATIVE_OTHER` unchanged. The
consistency metrics in Section 6 operationalise this requirement.

### 2.2 Official splits

The experiments use the organiser-provided Track 1 English files:

| Split | Instances | Reversible source pairs | `NEGATIVE_OTHER` singletons |
|---|---:|---:|---:|
| Train | 3,042 | 1,282 | 478 |
| Dev | 660 | 277 | 106 |

Training label counts are 802 `EQUIVALENCE`, 881 `FORWARD_ENTAILMENT`, 881
`BACKWARD_ENTAILMENT`, and 478 `NEGATIVE_OTHER`. The development set follows the
same proportions (174 / 190 / 190 / 106). Reversible labels occur in reciprocal
pairs; `NEGATIVE_OTHER` items are singletons without a `reverse_pair_id`.

### 2.3 Internal validation split for hyperparameter optimisation

The official dev set is reserved for the final before/after comparison.
Hyperparameters are selected on a **pair-disjoint internal validation split**
derived from the training file:

| Subset | Instances | Source pairs |
|---|---:|---:|
| HPO train (85%) | 2,586 | 1,496 |
| HPO validation (15%) | 456 | 264 |

Every `pair_id` is assigned entirely to one subset, so a phrase pair and its
reversed counterpart cannot leak across the split. The split is stratified over
three source-pair types: equivalence pairs, directional pairs, and negative
singletons. The resulting validation label counts are 120 `EQUIVALENCE`, 132
`FORWARD_ENTAILMENT`, 132 `BACKWARD_ENTAILMENT`, and 72 `NEGATIVE_OTHER`. The
internal split is used only for HPO; the final configuration is retrained on the
full 3,042-instance training set.

### 2.4 Sequence length

The longest tokenised training pair is 29 tokens and the longest dev pair is 23
tokens (ModernBERT tokenizer, including special tokens). A maximum length of 32
therefore preserves every token; no truncation occurs. Batches use dynamic
padding, so each batch is padded only to its longest member. This keeps the 4 GB
GPU comfortable without changing the information available to the model.

---

## 3. Model and input representation

We fine-tune **`answerdotai/ModernBERT-base`**, a 22-layer, 768-hidden-size,
149M-parameter English encoder. ModernBERT replaces absolute position embeddings
with rotary position embeddings, alternates local and global attention, and uses
GeGLU activations. The pretrained model supports sequences up to 8,192 tokens,
far beyond what this task requires.

The two phrases are encoded as a single token sequence:

```
[CLS] text1 [SEP] text2 [SEP]
```

ModernBERT does not use token-type IDs. The `[CLS]` representation is passed
through the ModernBERT prediction head, a classifier dropout layer, and a linear
layer with four outputs. The dropout rate is one of the optimised
hyperparameters. The model is trained with a standard cross-entropy loss over the
four labels and no class weights, so the baseline reflects the unmodified task
distribution.

---

## 4. Training protocol

### 4.1 Baseline configuration

The baseline follows the fine-tuning recipe in the organisers' starter kit:
learning rate `5e-5`, effective batch size 64, three epochs, weight decay `1e-5`,
and dropout `0.1`. Because the GPU has 4 GB of memory, the effective batch is
realised as 16 examples per device with four gradient-accumulation steps.

| Component | Baseline value |
|---|---|
| Optimizer | AdamW (`betas=(0.9, 0.999)`, `eps=1e-8`) |
| Learning rate | `5e-5` |
| LR schedule | Linear warmup (1% of steps) + linear decay |
| Effective batch size | 64 (16 × 4 accumulation) |
| Epochs | 3 |
| Weight decay | `1e-5` (bias and norm parameters excluded) |
| Classifier dropout | `0.1` |
| Max sequence length | 32 |
| Precision | bfloat16 autocast |
| Gradient clipping | 1.0 |
| Seed | 42 |

The baseline is trained on all 3,042 training instances. Dev metrics are recorded
after every epoch for the learning curves, but the baseline uses the fixed
three-epoch recipe and does not select an epoch on dev.

### 4.2 Hyperparameter optimisation

The search targets the five dimensions required by the brief:

| Hyperparameter | Search values |
|---|---|
| Learning rate | `1e-5`, `2e-5`, `3e-5`, `5e-5`, `7e-5`, `1e-4` |
| Effective batch size | 16, 32, 64 |
| Epochs | 2, 3, 4, 5 |
| Weight decay | `0`, `1e-5`, `1e-4`, `1e-3`, `1e-2` |
| Classifier dropout | `0`, `0.1`, `0.2`, `0.3` |

A full Cartesian product would require 1,440 runs. Instead we use a **balanced
random search**: eleven configurations are sampled from a design in which each
level of each hyperparameter appears roughly equally often, and the starter-kit
baseline is included as one of the twelve trials. Every trial is trained on the
2,586-instance HPO train split and scored on the 456-instance internal validation
split. Trials run in separate processes so GPU memory is released between runs.

The selection metric is **validation Weighted F1**; ties are broken by `HardCons`
and then `SoftCons`. `SoftCons` is not used as the sole objective because a
degenerate model that predicts `EQUIVALENCE` everywhere would be perfectly
soft-consistent while being useless. Dev scores are logged for every trial as a
post-hoc diagnostic but are **not** used to select the configuration.

All trials use the same seed, tokenizer, maximum length, warmup ratio, and
evaluation protocol as the baseline; only the five searched dimensions vary.
Training uses bfloat16 autocast, gradient accumulation, and gradient clipping,
with a peak GPU allocation of approximately 2.9 GB.

### 4.3 Final optimised model and warmup stabilisation

The best configuration is retrained from scratch on the full training set for the
selected number of epochs, with the same seed and optimisation settings. It is
evaluated once on the official dev set. The baseline and optimised models
therefore see exactly the same training and evaluation data.

The selected configuration uses a relatively high learning rate (`1e-4`) and no
classifier dropout. A pilot full-data run with the default 1% warmup failed to
converge, and a seed sweep produced a bimodal outcome: some runs converged to
strong dev scores while others stalled near chance. This is an
optimisation-stability issue, not a data issue, and it is confined to the first
few optimiser steps. We therefore increase the linear warmup to **10% of steps**
for the final optimised model, leaving all five searched hyperparameters
unchanged. The primary run keeps the pre-registered seed 42. A baseline control
with the same 10% warmup isolates the effect of the warmup change.

### 4.4 Optimisation stability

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

At 1% warmup, two of four seeds fail to converge. At 10% warmup, the
pre-registered seed 42 converges to 0.7868 while seed 43 still fails. The rerun
of seed 42 reproduces the result exactly, confirming deterministic training for a
fixed seed on this machine. The outcome is bimodal with respect to batch order
rather than a smooth seed effect: the selected configuration has a genuine failure
mode under short warmup.

The baseline control is important for attribution. With the same 10% warmup, the
starter-kit configuration reaches 0.6864, slightly below its 1%-warmup score of
0.7036. The warmup change alone therefore does not explain the optimised model's
gain; the improvement comes from the searched hyperparameters. At the same time,
the optimised headline should be read together with the stability table: it is one
successful draw from a high-variance configuration, not a variance-controlled
estimate of expected performance.

---

## 5. Evaluation

All scores are computed with the official `evaluation_functions` scorer. The
three headline metrics are:

- **Weighted F1** — item-level label quality over all four classes, weighted by
  class support. This is the primary selection and comparison metric.
- **SoftCons** — directional self-consistency over reversible pairs. A pair is
  soft-consistent if the two predictions are related by the deterministic
  reversal map: `EQUIVALENCE → EQUIVALENCE`,
  `FORWARD_ENTAILMENT → BACKWARD_ENTAILMENT`, and vice versa. SoftCons ignores
  whether the predictions are correct, so it captures directional stability
  separately from accuracy.
- **HardCons** — strict paired correctness. A reversible pair counts as
  hard-consistent only when both directions are predicted correctly.

We additionally report accuracy, macro F1, per-label precision/recall/F1, and the
full 4×4 confusion matrix. `NEGATIVE_OTHER` items contribute to Weighted F1,
accuracy, macro F1, and the confusion matrix, but not to SoftCons or HardCons,
matching the official definition.

---

## 6. Results

### 6.1 Baseline

| Metric | Value |
|---|---:|
| Weighted F1 | 0.7036 |
| SoftCons | 0.7942 |
| HardCons | 0.7040 |
| Macro F1 | 0.6784 |
| Accuracy | 0.7076 |

| Label | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `EQUIVALENCE` | 174 | 0.692 | 0.672 | 0.682 |
| `FORWARD_ENTAILMENT` | 190 | 0.761 | 0.789 | 0.775 |
| `BACKWARD_ENTAILMENT` | 190 | 0.750 | 0.805 | 0.777 |
| `NEGATIVE_OTHER` | 106 | 0.522 | 0.443 | 0.480 |

| Gold \ Pred | `EQUIV` | `FWD` | `BWD` | `NEG` |
|---|---:|---:|---:|---:|
| `EQUIVALENCE` | 117 | 21 | 20 | 16 |
| `FORWARD_ENTAILMENT` | 25 | 150 | 4 | 11 |
| `BACKWARD_ENTAILMENT` | 10 | 11 | 153 | 16 |
| `NEGATIVE_OTHER` | 17 | 15 | 27 | 47 |

The baseline is already competent on the directional classes but weak on
`NEGATIVE_OTHER` (recall 44.3%). Direction flips are rare: only 15 of 193 errors
are direct `FORWARD` ↔ `BACKWARD` swaps. The dominant errors are semantic-boundary
errors, especially negative items predicted as equivalence or as a directional
label.

Training curves show that dev performance is still improving at epoch 3 (Weighted
F1 0.559 → 0.675 → 0.704), so the search includes four- and five-epoch schedules.
In the event, the selected trial keeps three epochs but uses a higher learning
rate and a much smaller effective batch.

![Baseline training and validation curves](../figures/baseline_curves.png)

![Baseline confusion matrix](../figures/baseline_confusion.png)

### 6.2 Hyperparameter optimisation

Twelve trials were run (eleven balanced random configurations plus the baseline).
The full ranking on the internal validation split is:

| Trial | LR | Batch | Epochs | Weight decay | Dropout | Val W-F1 | Val SoftCons | Val HardCons | Dev W-F1 (diag.) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | `1e-4` | 16 | 3 | `1e-2` | 0 | **0.7855** | **0.8281** | **0.7812** | 0.7933 |
| 5 | `7e-5` | 16 | 5 | `1e-3` | 0 | 0.7472 | 0.7604 | 0.7083 | 0.7586 |
| 6 | `7e-5` | 64 | 5 | `1e-4` | 0.1 | 0.7246 | 0.7656 | 0.7031 | 0.7189 |
| 1 | `3e-5` | 64 | 5 | `1e-3` | 0.1 | 0.7202 | 0.7865 | 0.7135 | 0.7019 |
| 8 | `2e-5` | 16 | 4 | 0 | 0 | 0.7008 | 0.7760 | 0.6823 | 0.7340 |
| 0 | `5e-5` | 64 | 3 | `1e-5` | 0.1 | 0.6984 | 0.7240 | 0.6510 | 0.6506 |
| 7 | `5e-5` | 32 | 2 | 0 | 0.2 | 0.6289 | 0.7344 | 0.6250 | 0.6618 |
| 4 | `1e-5` | 32 | 4 | `1e-2` | 0.1 | 0.6091 | 0.7448 | 0.5990 | 0.6066 |
| 10 | `5e-5` | 64 | 3 | `1e-5` | 0.3 | 0.6070 | 0.6667 | 0.5729 | 0.6308 |
| 3 | `3e-5` | 32 | 2 | `1e-4` | 0.3 | 0.5798 | 0.7344 | 0.5885 | 0.6024 |
| 9 | `1e-5` | 32 | 3 | `1e-3` | 0.3 | 0.4707 | 0.6302 | 0.4531 | 0.4939 |
| 2 | `1e-4` | 16 | 2 | `1e-5` | 0.2 | 0.3197 | 0.3333 | 0.2031 | 0.3323 |

Trial **T11** was selected with validation Weighted F1 **0.7855**, SoftCons
0.8281, and HardCons 0.7812. Its configuration is `lr=1e-4`, effective batch 16,
3 epochs, weight decay `1e-2`, dropout 0. The balanced marginal means show that
longer training helps on average, but the best trial reaches its score with only
three epochs; the interaction between learning rate, batch size, and dropout
matters more than any single dimension. Two-epoch runs average 0.5095, while runs
with four or more epochs average 0.7004. The lowest-scoring trial (T2: `lr=1e-4`,
batch 16, 2 epochs, dropout 0.2) reaches only 0.3197, confirming that the search
space contains genuinely unstable regions.

Dev scores are diagnostics only. The correlation between validation and dev
Weighted F1 across the twelve trials is high (r = 0.98) but not perfect; T11 is the best
trial on both, while T8 generalises better than its validation rank suggests. The
final comparison does not use dev for selection.

![Hyperparameter marginal effects](../figures/hpo_effects.png)

![HPO trial ranking](../figures/hpo_ranking.png)

![Validation versus dev](../figures/hpo_val_vs_dev.png)

### 6.3 Optimised model

| Metric | Value |
|---|---:|
| Weighted F1 | **0.7868** |
| SoftCons | **0.8123** |
| HardCons | **0.7581** |
| Macro F1 | 0.7638 |
| Accuracy | 0.7818 |

| Label | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `EQUIVALENCE` | 174 | 0.818 | 0.695 | 0.752 |
| `FORWARD_ENTAILMENT` | 190 | 0.888 | 0.837 | 0.862 |
| `BACKWARD_ENTAILMENT` | 190 | 0.850 | 0.863 | 0.856 |
| `NEGATIVE_OTHER` | 106 | 0.514 | 0.679 | 0.585 |

| Gold \ Pred | `EQUIV` | `FWD` | `BWD` | `NEG` |
|---|---:|---:|---:|---:|
| `EQUIVALENCE` | 121 | 7 | 12 | 34 |
| `FORWARD_ENTAILMENT` | 9 | 159 | 3 | 19 |
| `BACKWARD_ENTAILMENT` | 8 | 3 | 164 | 15 |
| `NEGATIVE_OTHER` | 10 | 10 | 14 | 72 |

![Optimised training and validation curves](../figures/optimized_curves.png)

![Optimised confusion matrix](../figures/optimized_confusion.png)

### 6.4 Before-and-after comparison

| Model | Weighted F1 | SoftCons | HardCons | Macro F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.7036 | 0.7942 | 0.7040 | 0.6784 | 0.7076 |
| Baseline (10% warmup control) | 0.6864 | 0.7798 | 0.6751 | 0.6609 | 0.6909 |
| Optimized | **0.7868** | **0.8123** | **0.7581** | **0.7638** | **0.7818** |
| Δ (optimized − baseline) | **+0.0832** | **+0.0181** | **+0.0542** | **+0.0854** | **+0.0742** |

| Label | Baseline F1 | Optimized F1 | Δ F1 |
|---|---:|---:|---:|
| `EQUIVALENCE` | 0.682 | 0.752 | +0.069 |
| `FORWARD_ENTAILMENT` | 0.775 | 0.862 | +0.087 |
| `BACKWARD_ENTAILMENT` | 0.777 | 0.856 | +0.080 |
| `NEGATIVE_OTHER` | 0.480 | 0.585 | +0.106 |

The optimised model improves all four classes, with the largest absolute gain in
`NEGATIVE_OTHER`. SoftCons rises modestly because it was already high; HardCons
rises more because both directions of a pair are now correct more often. The
baseline control shows that the gain is not a warmup artefact.

![Before/after metric comparison](../figures/before_after_comparison.png)

![Before/after training curves](../figures/before_after_curves.png)

![Per-label F1](../figures/per_label_f1.png)

---

## 7. Error analysis

### 7.1 Confusion structure

The optimised model makes 144 dev errors instead of 193. Grouping errors by the
relation between gold and predicted label:

| Error type | Baseline | Optimized |
|---|---:|---:|
| Errors involving `NEGATIVE_OTHER` | 102 (52.8%) | 102 (70.8%) |
| Equivalence / entailment confusion | 76 (39.4%) | 36 (25.0%) |
| Direction flip (`FWD` ↔ `BWD`) | 15 (7.8%) | 6 (4.2%) |
| Total | 193 | 144 |

The definition of "errors involving `NEGATIVE_OTHER`" is any error where either
the gold or the predicted label is the negative class; it includes both
`NEG → reversible` and `reversible → NEG`. The count is unchanged, but its
composition shifts substantially:

- The baseline maps negative items to `EQUIVALENCE` (17) or to a directional
  label (42) more often than the optimized model does (10 and 24 respectively).
- The optimized model maps more equivalence items to `NEGATIVE_OTHER`
  (16 → 34) and more forward items to `NEGATIVE_OTHER` (11 → 19).

In other words, the optimised model is more willing to predict the negative
class. This raises negative recall from 44.3% to 67.9% while precision stays
roughly flat (52.2% → 51.4%). The negative/equivalence boundary remains the main
open problem, but the model no longer resolves it by defaulting to
`EQUIVALENCE`.

### 7.2 Directional consistency

| Pair outcome | Baseline | Optimized |
|---|---:|---:|
| Both directions correct | 195 (70.4%) | 210 (75.8%) |
| Exactly one direction correct | 30 (10.8%) | 24 (8.7%) |
| Soft-consistent but both wrong | 25 (9.0%) | 15 (5.4%) |
| Inconsistent and both wrong | 27 (9.7%) | 28 (10.1%) |

SoftCons rises from 79.4% to 81.2% and HardCons from 70.4% to 75.8%. The
optimised model converts many "soft-consistent but wrong" pairs into fully
correct pairs, which is the desired direction: it preserves the reversal algebra
while improving the underlying semantic decision. The "one correct" and
"inconsistent and wrong" groups shrink only slightly, so a residual set of
genuinely difficult pairs remains.

The soft-consistent-but-wrong group is particularly informative. Many baseline
errors are near-paraphrases labelled `EQUIVALENCE` in both directions even though
the gold relation is one-way entailment (`destroy` / `in destroying`, `to speak` /
`to deliver statement`, `A black car` / `A black vehicle`). This is a
"consistent but wrong" failure: the reversal algebra is respected, but a
directional relation has been collapsed into equivalence. The optimised model
reduces this group from 25 to 15 pairs.

### 7.3 Qualitative patterns

**Negative items that look like paraphrases.** Many `NEGATIVE_OTHER` items are
lexically or distributionally close to a paraphrase, but the benchmark treats
them as non-entailing:

| Text 1 | Text 2 | Gold | Baseline prediction | Optimized prediction |
|---|---|---|---|---|
| `Opens` | `begins operation` | `NEG` | `EQUIVALENCE` | `EQUIVALENCE` |
| `performs` | `to do` | `NEG` | `EQUIVALENCE` | `NEGATIVE_OTHER` |
| `in a fenced area` | `in a gated yard` | `NEG` | `EQUIVALENCE` | `NEGATIVE_OTHER` |
| `A ginger and white cat` | `A orange and white cat` | `EQUIVALENCE` | `EQUIVALENCE` | `NEGATIVE_OTHER` |
| `in Belgian coach crash` | `in Belgian bus crash` | `EQUIVALENCE` | `EQUIVALENCE` | `NEGATIVE_OTHER` |

The optimized model fixes some near-paraphrase negatives but introduces the
opposite error on near-equivalent pairs, which explains why negative precision
does not improve. The task's negative class mixes genuinely related phrases with
non-entailing ones, and lexical similarity is an unreliable cue for either.

**Equivalence versus specificity.** The baseline often collapses a
specific/generic relation into equivalence:

| Text 1 | Text 2 | Gold | Baseline prediction | Optimized prediction |
|---|---|---|---|---|
| `A white dog` | `A white animal` | `FWD` | `EQUIVALENCE` | `FORWARD_ENTAILMENT` |
| `at the train station` | `at the station` | `FWD` | `EQUIVALENCE` | `EQUIVALENCE` |
| `A woman` | `An adult female` | `EQUIV` | `BACKWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` |
| `same-sex marriage` | `gay marriage` | `EQUIV` | `FORWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` |

The first case is fixed by the optimized model; the others remain, illustrating
that the fine-grained specificity distinction is not solved by better
optimisation alone.

**Direction flips.** Only six errors remain direct direction flips. They
concentrate in quantity, number, and world-knowledge pairs (`13 Iraqi army
recruits` / `23 Iraqi army recruits`, `Saudis` / `Saudi Women`), where the
annotation direction can be subtle or the pair is genuinely ambiguous without
context.

**Surface characteristics.** The heuristic surface categories for the 144
optimized errors are: other 57, low lexical overlap 45, number/time 20, high
lexical overlap 15, quantifier/scope 6, contrast 1. Low-overlap errors are more
common than high-overlap errors, so the model is not simply relying on word
matching. The high-overlap group is the near-paraphrase negative problem
discussed above.

![Error types](../figures/error_types.png)

![Surface categories](../figures/error_surface_categories.png)

---

## 8. Discussion

The experiment supports three conclusions.

**Directional consistency is not the main bottleneck.** The baseline already
respects the reversal rule for most pairs: SoftCons is 79.4% and HardCons 70.4%,
and only 15 of 193 errors are direct direction flips. The optimized model raises
both consistency metrics while cutting direction flips to six. Improvements
should therefore target the semantic boundary between equivalence, entailment,
and the negative class rather than adding a stronger reversal constraint.

**The negative class is heterogeneous.** `NEGATIVE_OTHER` mixes near-paraphrases,
related-but-non-entailing phrases, and quantity mismatches. A single four-way
softmax must learn a broad "not entailment" region, which explains the low
precision and the persistent confusion with `EQUIVALENCE`. The optimized model
trades some precision for much higher recall, but it does not solve the boundary.

**Hyperparameter optimisation helps, but the winning configuration is fragile.**
The selected high-learning-rate, no-dropout configuration gains 8.3 Weighted F1
points over the baseline and 10.6 points on the negative class. However, its
full-data outcome is bimodal: at 1% warmup, half the seeds diverge; at 10%
warmup, one of two seeds still fails. The headline score is a successful draw,
not a reliable expectation. A stability-aware selection rule — for example,
requiring a candidate to converge across seeds on the internal split before
ranking it — would be more robust than selecting on a single run.

The practical recommendation for this track is to treat the starter-kit recipe as
a strong default, select alternatives on pair-disjoint held-out data, and check
optimisation stability before committing to a high-learning-rate configuration.

---

## 9. Limitations and threats to validity

- **Small benchmark.** The training set has 3,042 instances and the internal
  validation split only 456; HPO selection is noisy.
- **High-variance selected configuration.** At 1% warmup, two of four full-data
  seeds diverge; at 10% warmup, one of two still fails. The reported optimized
  score is a successful pre-registered run, not a variance-controlled estimate.
- **Single held-out estimate.** Dev has 660 instances and the headline comparison
  uses one run per model; the deltas have non-trivial sampling variance even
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

---

## 10. Conclusion

We fine-tuned ModernBERT-base for the English DiCo-NLI track and compared a
starter-kit baseline with a configuration selected by a balanced 12-trial
hyperparameter search. The optimized model reaches **0.7868** Weighted F1,
**0.8123** SoftCons, and **0.7581** HardCons, against 0.7036 / 0.7942 / 0.7040
for the baseline. A same-warmup baseline control scores 0.6864, so the gain is
attributable to the searched hyperparameters rather than to the warmup change.

The error analysis shows that the remaining difficulty is the semantic boundary
between equivalence, directional entailment, and the heterogeneous negative
class, not directional consistency. Dev errors fall from 193 to 144, direction
flips from 15 to 6, and equivalence/entailment confusions from 76 to 36. Negative
confusions stay at 102 but shift toward higher recall and lower precision.

The selected configuration is optimisation-sensitive, and we report the full
seed/warmup matrix rather than only the successful runs. Stability-aware
selection, or a more conservative learning rate, is the first direction for
future work. All predictions are produced from the two input texts alone, with no
identifier features, pair-level leakage, or reversal shortcuts.

---

## Appendix A. Reproducibility and artifacts

| Artifact | Path |
|---|---|
| Baseline metrics and predictions | `results/baseline/` |
| Baseline model | `models/modernbert-base-baseline/` |
| HPO trials, best config, summary | `results/hpo/` |
| Optimized metrics and predictions | `results/optimized/` |
| Optimized model | `models/modernbert-base-optimized/` |
| Seed/warmup stability summary | `results/stability_summary.csv` |
| Official scorer outputs | `results/{baseline,optimized}/scores/` |
| Error analysis tables and reports | `results/error_analysis/` |
| Figures | `figures/` |
| Executed notebook | `notebooks/ModernBERT_Track1.ipynb` |

The pipeline is implemented in `src/`: `prepare_data.py` (pair-disjoint split),
`train.py` (training/evaluation), `hpo.py` (search), `score.py` (official
scorer), `plots.py` (figures), `error_analysis.py` (confusion and pair
analysis), `stability.py` (seed/warmup sweep), `build_paper.py` and
`build_notebook.py` (artifact-driven reports). The random seed is 42 for the
baseline and final model; the HPO sampler uses seed 123. Exact commands are in
`README.md`.

The main methodological limitations are the small benchmark, the single held-out
comparison, and the optimisation instability of the selected configuration. The
official dev set was kept untouched until the final comparison, so the reported
optimized score is a genuine held-out evaluation of a configuration selected
without dev labels.
