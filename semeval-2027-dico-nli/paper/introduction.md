# Introduction

Natural language inference (NLI) is usually framed as a single decision over an
ordered premise–hypothesis pair.  DiCo-NLI adds a second requirement: a system's
decisions should remain compatible when the same pair is presented in the
opposite direction.  For reversible relations, swapping the two phrases must swap
`FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT`, while `EQUIVALENCE` stays
unchanged.  The benchmark therefore measures not only whether a model is correct,
but whether it is *directionally consistent*.

This project studies the English track of SemEval-2027 Task 2 with
**ModernBERT-base**, a modern encoder-only Transformer.  The goal is threefold:
establish a reproducible baseline with the organizers' fine-tuning recipe,
improve it through hyperparameter optimization, and understand the remaining
errors through confusion-matrix and pair-level analysis.

The contributions are:

1. A text-only ModernBERT-base baseline for four-way DiCo-NLI classification,
   trained and evaluated with the official data and scorer.
2. A balanced 12-trial hyperparameter search over learning rate, batch size,
   epochs, weight decay, and dropout, selected on a pair-disjoint internal
   validation split rather than the official dev set.
3. A before/after comparison on Weighted F1, SoftCons, and HardCons, with
   training/validation curves and confusion matrices.
4. A qualitative and quantitative error analysis showing that directional
   instability is not the dominant failure mode; the harder problem is the
   semantic boundary between equivalence, one-way entailment, and the
   heterogeneous negative class.

All predictions are based solely on the two input texts.  Identifiers, pair
relationships, and reversed counterparts are never used as model features, and no
post-hoc reversal rule is applied.
