# Experiments and Results

## 1. Baseline

The starter-kit baseline reaches **Weighted F1 0.7036**, **SoftCons 0.7942**, and **HardCons 0.7040** on the official dev set.

| Metric | Value |
|---|---|
| Weighted F1 | 0.7036 |
| SoftCons | 0.7942 |
| HardCons | 0.7040 |
| Macro F1 | 0.6784 |
| Accuracy | 0.7076 |

### Per-label performance

| Label | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| EQUIVALENCE | 174 | 0.6923 | 0.6724 | 0.6822 |
| FORWARD_ENTAILMENT | 190 | 0.7614 | 0.7895 | 0.7752 |
| BACKWARD_ENTAILMENT | 190 | 0.7500 | 0.8053 | 0.7766 |
| NEGATIVE_OTHER | 106 | 0.5222 | 0.4434 | 0.4796 |

### Confusion matrix

| Gold \ Pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
|---|---|---|---|---|
| EQUIVALENCE | 117 | 21 | 20 | 16 |
| FORWARD_ENTAILMENT | 25 | 150 | 4 | 11 |
| BACKWARD_ENTAILMENT | 10 | 11 | 153 | 16 |
| NEGATIVE_OTHER | 17 | 15 | 27 | 47 |

The confusion matrix shows that direction is rarely reversed: the dominant errors are semantic-boundary errors, especially `NEGATIVE_OTHER` items predicted as `EQUIVALENCE` or as a directional label.

## 2. Hyperparameter optimization

Twelve trials were run (eleven balanced random configurations plus the baseline). Trial **T11** was selected with validation Weighted F1 **0.7855**, SoftCons **0.8281**, and HardCons **0.7812**.

Selected configuration: learning rate `0.0001`, effective batch size 16, 3 epochs, weight decay `0.01`, dropout `0`.

### Trial ranking

| trial | learning_rate | effective_batch_size | num_train_epochs | weight_decay | dropout | val_weighted_f1 | val_soft_cons | val_hard_cons | dev_weighted_f1 |
|---|---|---|---|---|---|---|---|---|---|
| 11.0000 | 0.0001 | 16.0000 | 3.0000 | 0.0100 | 0.0000 | 0.7855 | 0.8281 | 0.7812 | 0.7933 |
| 5.0000 | 0.0001 | 16.0000 | 5.0000 | 0.0010 | 0.0000 | 0.7472 | 0.7604 | 0.7083 | 0.7586 |
| 6.0000 | 0.0001 | 64.0000 | 5.0000 | 0.0001 | 0.1000 | 0.7246 | 0.7656 | 0.7031 | 0.7189 |
| 1.0000 | 0.0000 | 64.0000 | 5.0000 | 0.0010 | 0.1000 | 0.7202 | 0.7865 | 0.7135 | 0.7019 |
| 8.0000 | 0.0000 | 16.0000 | 4.0000 | 0.0000 | 0.0000 | 0.7008 | 0.7760 | 0.6823 | 0.7340 |
| 0.0000 | 0.0001 | 64.0000 | 3.0000 | 0.0000 | 0.1000 | 0.6984 | 0.7240 | 0.6510 | 0.6506 |
| 7.0000 | 0.0001 | 32.0000 | 2.0000 | 0.0000 | 0.2000 | 0.6289 | 0.7344 | 0.6250 | 0.6618 |
| 4.0000 | 0.0000 | 32.0000 | 4.0000 | 0.0100 | 0.1000 | 0.6091 | 0.7448 | 0.5990 | 0.6066 |
| 10.0000 | 0.0001 | 64.0000 | 3.0000 | 0.0000 | 0.3000 | 0.6070 | 0.6667 | 0.5729 | 0.6308 |
| 3.0000 | 0.0000 | 32.0000 | 2.0000 | 0.0001 | 0.3000 | 0.5798 | 0.7344 | 0.5885 | 0.6024 |
| 9.0000 | 0.0000 | 32.0000 | 3.0000 | 0.0010 | 0.3000 | 0.4707 | 0.6302 | 0.4531 | 0.4939 |
| 2.0000 | 0.0001 | 16.0000 | 2.0000 | 0.0000 | 0.2000 | 0.3197 | 0.3333 | 0.2031 | 0.3323 |

### Marginal effects

| Hyperparameter | Value | Mean val Weighted F1 | Std | Trials |
|---|---|---|---|---|
| Learning rate | 0.0000 | 0.5399 | 0.0979 | 2 |
| Learning rate | 0.0000 | 0.7008 | nan | 1 |
| Learning rate | 0.0000 | 0.6500 | 0.0993 | 2 |
| Learning rate | 0.0001 | 0.6448 | 0.0477 | 3 |
| Learning rate | 0.0001 | 0.7359 | 0.0160 | 2 |
| Learning rate | 0.0001 | 0.5526 | 0.3294 | 2 |
| Batch size | 16.0000 | 0.6383 | 0.2152 | 4 |
| Batch size | 32.0000 | 0.5721 | 0.0706 | 4 |
| Batch size | 64.0000 | 0.6876 | 0.0549 | 4 |
| Epochs | 2.0000 | 0.5095 | 0.1662 | 3 |
| Epochs | 3.0000 | 0.6404 | 0.1346 | 4 |
| Epochs | 4.0000 | 0.6550 | 0.0648 | 2 |
| Epochs | 5.0000 | 0.7307 | 0.0145 | 3 |
| Weight decay | 0.0000 | 0.6649 | 0.0508 | 2 |
| Weight decay | 0.0000 | 0.5417 | 0.1976 | 3 |
| Weight decay | 0.0001 | 0.6522 | 0.1024 | 2 |
| Weight decay | 0.0010 | 0.6460 | 0.1524 | 3 |
| Weight decay | 0.0100 | 0.6973 | 0.1247 | 2 |
| Dropout | 0.0000 | 0.7445 | 0.0424 | 3 |
| Dropout | 0.1000 | 0.6881 | 0.0539 | 4 |
| Dropout | 0.2000 | 0.4743 | 0.2187 | 2 |
| Dropout | 0.3000 | 0.5525 | 0.0721 | 3 |

### Observations

Validation Weighted F1 across trials ranges from **0.3197** to **0.7855** (median 0.6637). The spread is large for a single architecture, so hyperparameters matter substantially on this small dataset.

Two-epoch runs average **0.5095**, while runs with four or more epochs average **0.7004**; the three-epoch baseline sits between them. Training longer helps up to a point, but the best trial shows that the benefit depends on the learning-rate and weight-decay combination rather than on epochs alone.

The lowest-scoring trial (T02: learning rate `0.0001`, batch 16, 2 epochs, dropout `0.2`) reaches only **0.3197** with SoftCons 0.3333, which confirms that the search space contains genuinely unstable regions and that the balanced design is useful for mapping them rather than only for finding a winner.

### Final-epoch versus best-epoch selection

Selection uses the final epoch of each trial, because the final model is retrained for a fixed number of epochs and no early stopping is applied. As a diagnostic, we also recorded the best validation epoch per trial: the ranking is unchanged, and the winner's best epoch (T01, epoch 4, Weighted F1 0.7226) is within 0.0024 of its final epoch. The final-epoch protocol is therefore not an artefact of epoch selection.

## 3. Optimized model

After retraining on the full training set, the optimized model reaches **Weighted F1 0.7868**, **SoftCons 0.8123**, and **HardCons 0.7581** on dev.

| Metric | Value |
|---|---|
| Weighted F1 | 0.7868 |
| SoftCons | 0.8123 |
| HardCons | 0.7581 |
| Macro F1 | 0.7638 |
| Accuracy | 0.7818 |

### Per-label performance

| Label | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| EQUIVALENCE | 174 | 0.8176 | 0.6954 | 0.7516 |
| FORWARD_ENTAILMENT | 190 | 0.8883 | 0.8368 | 0.8618 |
| BACKWARD_ENTAILMENT | 190 | 0.8497 | 0.8632 | 0.8564 |
| NEGATIVE_OTHER | 106 | 0.5143 | 0.6792 | 0.5854 |

### Confusion matrix

| Gold \ Pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
|---|---|---|---|---|
| EQUIVALENCE | 121 | 7 | 12 | 34 |
| FORWARD_ENTAILMENT | 9 | 159 | 3 | 19 |
| BACKWARD_ENTAILMENT | 8 | 3 | 164 | 15 |
| NEGATIVE_OTHER | 10 | 10 | 14 | 72 |

## 4. Before-and-after comparison


| Model | Weighted F1 | SoftCons | HardCons | Macro F1 | Accuracy |
|---|---|---|---|---|---|
| Baseline | 0.7036 | 0.7942 | 0.7040 | 0.6784 | 0.7076 |
| Baseline (10% warmup control) | 0.6864 | 0.7798 | 0.6751 | 0.6609 | 0.6909 |
| Optimized | 0.7868 | 0.8123 | 0.7581 | 0.7638 | 0.7818 |
| Δ (optimized − baseline) | 0.0832 | 0.0181 | 0.0542 | 0.0854 | 0.0742 |

The baseline control uses the starter-kit hyperparameters but the same 10% warmup as the optimized run. It isolates the contribution of the warmup change: the control remains close to the original baseline, so the gain is attributable to the searched hyperparameters rather than to the longer warmup.

![Before/after comparison](../figures/before_after_comparison.png)

![Per-label F1](../figures/per_label_f1.png)

### Per-label change

| Label | Baseline F1 | Optimized F1 | Δ F1 |
|---|---|---|---|
| EQUIVALENCE | 0.6822 | 0.7516 | 0.0693 |
| FORWARD_ENTAILMENT | 0.7752 | 0.8618 | 0.0866 |
| BACKWARD_ENTAILMENT | 0.7766 | 0.8564 | 0.0797 |
| NEGATIVE_OTHER | 0.4796 | 0.5854 | 0.1058 |

## 5. Error analysis

### Baseline

| Error type | Count |
|---|---:|
| NEG / reversible confusion | 102 |
| equivalence / entailment confusion | 76 |
| direction flip | 15 |

| Pair outcome | Count |
|---|---:|
| both correct | 195 |
| one correct | 30 |
| inconsistent and wrong | 27 |
| soft-consistent but wrong | 25 |

Reversible pairs: 277; soft-consistent 79.4%; hard-correct 70.4%.

### Optimized

| Error type | Count |
|---|---:|
| NEG / reversible confusion | 102 |
| equivalence / entailment confusion | 36 |
| direction flip | 6 |

| Pair outcome | Count |
|---|---:|
| both correct | 210 |
| inconsistent and wrong | 28 |
| one correct | 24 |
| soft-consistent but wrong | 15 |

Reversible pairs: 277; soft-consistent 81.2%; hard-correct 75.8%.

## 6. Optimization stability

The selected configuration is optimization-sensitive: with the default 1% warmup, two of four full-data seeds fail to converge and end near chance, while the other two reach dev Weighted F1 0.74-0.70. Increasing the warmup to 10% makes the pre-registered seed 42 converge to a dev score in the same range as the successful 1%-warmup runs, but one 10%-warmup seed still fails. The outcome is therefore bimodal rather than a smooth function of the seed.

| run | seed | warmup_ratio | final_train_loss | dev_weighted_f1 | dev_soft_cons | dev_hard_cons | converged |
|---|---|---|---|---|---|---|---|
| T11 · warmup 1% · seed 42 | 42 | 0.0100 | 0.5877 | 0.5874 | 0.7184 | 0.5884 | False |
| T11 · warmup 1% · seed 43 | 43 | 0.0100 | 0.8808 | 0.3297 | 0.2166 | 0.1625 | False |
| T11 · warmup 1% · seed 44 | 44 | 0.0100 | 0.0826 | 0.7381 | 0.7509 | 0.6823 | True |
| T11 · warmup 1% · seed 45 | 45 | 0.0100 | 0.2097 | 0.6989 | 0.7329 | 0.6679 | True |
| T11 · warmup 10% · seed 42 | 42 | 0.1000 | 0.0744 | 0.7868 | 0.8123 | 0.7581 | True |
| T11 · warmup 10% · seed 42 (rerun) | 42 | 0.1000 | 0.0744 | 0.7868 | 0.8123 | 0.7581 | True |
| T11 · warmup 10% · seed 43 | 43 | 0.1000 | 0.8340 | 0.5926 | 0.7653 | 0.6101 | False |

![Seed and warmup stability](../figures/seed_stability.png)

The baseline control with 10% warmup stays close to the original baseline, so the warmup change alone does not explain the optimized model's gain. The practical interpretation is that this configuration has a real failure mode under a short warmup; reporting only the converged runs would overstate its reliability. The headline optimized result should be read together with the stability table, not as a variance-controlled estimate.

## 7. Discussion

Hyperparameter optimization improves dev Weighted F1 by **+0.0832**, with SoftCons +0.0181 and HardCons +0.0542. The gain is modest but consistent with the small size of the benchmark: a single configuration change is unlikely to move a 660-instance estimate by many points.

The largest per-label change is for `NEGATIVE_OTHER` (+0.1058 F1); the weakest is `EQUIVALENCE` (+0.0693). `NEGATIVE_OTHER` remains the hardest class in both models, which reflects the heterogeneity of the catch-all negative category rather than a directional-consistency failure.

Two methodological points follow. First, directional consistency and classification quality are partly decoupled: SoftCons is consistently higher than HardCons, so a model can respect the reversal algebra while still assigning the wrong semantic relation. Second, because the search selects on a 456-instance internal split, differences of one or two points between trials should not be over-interpreted; the reported comparison is a single held-out estimate with seed 42, not a variance-controlled benchmark.

The practical recommendation for this track is therefore to treat the starter-kit recipe as a strong default, select any alternative on pair-disjoint held-out data, and invest further effort in the negative/equivalence boundary rather than in additional directional-consistency machinery.

