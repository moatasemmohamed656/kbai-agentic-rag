# Error Analysis

## 1. Overall picture

The baseline reaches Weighted F1 0.7036, SoftCons 0.7942, and HardCons 0.7040 on
the 660-instance official dev set.  It makes 193 errors.  The confusion matrix is
dominated by three off-diagonal blocks:

| Gold → predicted | Count |
|---|---:|
| `NEGATIVE_OTHER` → `BACKWARD_ENTAILMENT` | 27 |
| `FORWARD_ENTAILMENT` → `EQUIVALENCE` | 25 |
| `EQUIVALENCE` → `FORWARD_ENTAILMENT` | 21 |
| `EQUIVALENCE` → `BACKWARD_ENTAILMENT` | 20 |
| `NEGATIVE_OTHER` → `EQUIVALENCE` | 17 |
| `EQUIVALENCE` → `NEGATIVE_OTHER` | 16 |
| `BACKWARD_ENTAILMENT` → `NEGATIVE_OTHER` | 16 |
| `NEGATIVE_OTHER` → `FORWARD_ENTAILMENT` | 15 |
| `FORWARD_ENTAILMENT` → `NEGATIVE_OTHER` | 11 |
| `BACKWARD_ENTAILMENT` → `FORWARD_ENTAILMENT` | 11 |
| `BACKWARD_ENTAILMENT` → `EQUIVALENCE` | 10 |
| `FORWARD_ENTAILMENT` → `BACKWARD_ENTAILMENT` | 4 |

Per-label F1 is 0.777 for `BACKWARD_ENTAILMENT`, 0.775 for
`FORWARD_ENTAILMENT`, 0.682 for `EQUIVALENCE`, and only 0.480 for
`NEGATIVE_OTHER`.  The negative class is the clear weak point: its recall is
44.3%, and most of its errors are predictions of a directional label or
`EQUIVALENCE`.

## 2. Error taxonomy

Grouping the 193 errors by the relationship between gold and predicted label:

| Error type | Count | Share |
|---|---:|---:|
| Negative / reversible confusion | 102 | 52.8% |
| Equivalence / entailment confusion | 76 | 39.4% |
| Direction flip (`FWD` ↔ `BWD`) | 15 | 7.8% |

The dominant failure is therefore **not** a reversal failure.  The model usually
preserves direction; it struggles to decide whether two phrases are equivalent,
one-directionally entailing, or merely related.

## 3. Directional consistency

`SoftCons` is 79.4% and `HardCons` is 70.4% over 277 reversible dev pairs.  The
joint pair outcomes are:

| Pair outcome | Count |
|---|---:|
| Both directions correct | 195 |
| Exactly one direction correct | 30 |
| Soft-consistent but both wrong | 25 |
| Inconsistent and both wrong | 27 |

About 70% of reversible pairs are fully solved in both directions, and another
11% are soft-consistent but semantically wrong.  The model is directionally
stable far more often than it is jointly correct, which matches the error
taxonomy: the remaining gap is primarily semantic boundary precision.

The soft-consistent-but-wrong group is particularly informative.  Many of these
pairs are near-paraphrases that the model labels `EQUIVALENCE` in both
directions, even though the gold relation is one-way entailment:

| Text 1 | Text 2 | Gold | Prediction (both directions) |
|---|---|---|---|
| `destroy` | `in destroying` | `FWD` / `BWD` | `EQUIVALENCE` / `EQUIVALENCE` |
| `to speak` | `to deliver statement` | `FWD` / `BWD` | `EQUIVALENCE` / `EQUIVALENCE` |
| `A black car` | `A black vehicle` | `FWD` / `BWD` | `EQUIVALENCE` / `EQUIVALENCE` |
| `its first memorial` | `remembered` | `FWD` / `BWD` | `EQUIVALENCE` / `EQUIVALENCE` |

This is a "consistent but wrong" failure: the reversal algebra is respected, but
the model has collapsed a directional relation into equivalence.  It is exactly
the behaviour that SoftCons and HardCons are designed to separate.

## 4. Representative errors

### 4.1 Negative items that look like paraphrases

Many `NEGATIVE_OTHER` items are lexically or distributionally close to a
paraphrase, but the benchmark treats them as non-entailing:

| Text 1 | Text 2 | Gold | Prediction | Confidence |
|---|---|---|---|---|
| `Opens` | `begins operation` | `NEGATIVE_OTHER` | `EQUIVALENCE` | 0.97 |
| `performs` | `to do` | `NEGATIVE_OTHER` | `EQUIVALENCE` | 0.95 |
| `in a fenced area` | `in a gated yard` | `NEGATIVE_OTHER` | `EQUIVALENCE` | 0.97 |
| `shaving` | `is carving` | `NEGATIVE_OTHER` | `EQUIVALENCE` | 0.99 |
| `two people` | `2` | `NEGATIVE_OTHER` | `FORWARD_ENTAILMENT` | 0.94 |

These are confident mistakes.  The model has learned that the two phrases are
semantically close, but the task's negative class also contains near-paraphrases,
thematically related phrases, and quantity/identity mismatches.  Lexical
similarity alone is therefore an unreliable cue for `NEGATIVE_OTHER`; the model
needs a sharper notion of whether the relation is *entailing* rather than merely
*related*.

### 4.2 Equivalence versus specificity

The second large group collapses a specific/generic relation into equivalence:

| Text 1 | Text 2 | Gold | Prediction | Confidence |
|---|---|---|---|---|
| `A white dog` | `A white animal` | `FORWARD_ENTAILMENT` | `EQUIVALENCE` | 0.91 |
| `at the train station` | `at the station` | `FORWARD_ENTAILMENT` | `EQUIVALENCE` | 0.90 |
| `A woman` | `An adult female` | `EQUIVALENCE` | `BACKWARD_ENTAILMENT` | 0.94 |
| `A woman and a man` | `a man and a woman` | `EQUIVALENCE` | `FORWARD_ENTAILMENT` | 0.92 |
| `same-sex marriage` | `gay marriage` | `EQUIVALENCE` | `FORWARD_ENTAILMENT` | 0.91 |

The first two are genuine one-way entailments that the model over-merges.  The
last three show the opposite failure: near-equivalent phrases whose surface form
or word order suggests a direction.  This is precisely the fine-grained
distinction that DiCo-NLI is designed to probe, and it is not solved by simply
making the model more sensitive to direction.

### 4.3 Direction flips

Only 15 errors are direct direction flips.  They concentrate in quantity and
world-knowledge pairs:

| Text 1 | Text 2 | Gold | Prediction | Confidence |
|---|---|---|---|---|
| `Saudis` | `Saudi Women` | `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | 0.99 |
| `Girls` | `Two girls` | `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | 0.84 |
| `13 Iraqi army recruits` | `23 Iraqi army recruits` | `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` | 0.79 |
| `with a top hat` | `wearing black formal wear & a black top hat` | `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` | 0.79 |
| `Five children` | `Nine children` | `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` | 0.66 |

Several of these are semantically odd or context-dependent (`Saudis` / `Saudi
Women`, `13` / `23` recruits), and the annotation direction may reflect a
specific reading of the source caption.  They illustrate that a small number of
errors are not purely model failures but reflect ambiguity in short,
out-of-context phrases.

## 5. Surface characteristics

The heuristic surface categories for baseline errors are:

| Category | Count |
|---|---:|
| Other | 94 |
| Low lexical overlap | 53 |
| Number/time | 22 |
| High lexical overlap | 16 |
| Quantifier/scope | 5 |
| Contrast | 3 |

Low-overlap errors are more common than high-overlap errors, so the model is not
simply relying on word matching.  The high-overlap group is nevertheless
important: these are cases where the surface forms are close but the entailment
relation is not, exactly the near-paraphrase negatives discussed above.
Quantifier and contrast cues are rare in this phrase-level dataset, so their
counts should not be over-interpreted.

## 6. Implications

The error analysis suggests three conclusions.

1. **Directional consistency is not the main bottleneck.**  The model already
   respects the reversal rule for most pairs; `SoftCons` is substantially higher
   than `HardCons`.  Improvements should target the semantic boundary between
   equivalence, entailment, and the negative class rather than adding a stronger
   reversal constraint.
2. **The negative class is heterogeneous.**  `NEGATIVE_OTHER` mixes near-paraphrases,
   related-but-non-entailing phrases, and quantity mismatches.  A single
   four-way softmax must learn a broad "not entailment" region, which explains
   its low recall and its frequent confusion with `EQUIVALENCE`.
3. **Short phrases amplify ambiguity.**  Without sentence context, a few pairs
   depend on world knowledge or annotation convention.  This is a limitation of
   the benchmark as much as of the model, and it argues for reporting
   pair-level outcomes alongside aggregate F1.

These observations motivate the before/after comparison: a useful HPO
configuration should improve the negative and equivalence boundaries without
sacrificing the already strong directional consistency.
