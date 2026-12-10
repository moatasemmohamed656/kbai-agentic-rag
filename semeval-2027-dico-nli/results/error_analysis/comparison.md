# Error analysis — before/after comparison

## Error type composition

| Run | Errors | Direction flips | NEG / reversible | Equiv / entailment | Other |
|---|---|---|---|---|---|
| baseline | 193 | 15 | 102 | 76 | 0 |
| optimized | 144 | 6 | 102 | 36 | 0 |

## Reversible-pair outcomes

| Run | Pairs | Both correct | One correct | Soft-consistent but wrong | Inconsistent and wrong |
|---|---|---|---|---|---|
| baseline | 277 | 195 | 30 | 25 | 27 |
| optimized | 277 | 210 | 24 | 15 | 28 |

## Largest reductions in confusion pairs

| Gold | Predicted | Baseline | Optimized | Change |
|---|---|---|---|---|
| FORWARD_ENTAILMENT | EQUIVALENCE | 25 | 9 | -16 |
| EQUIVALENCE | FORWARD_ENTAILMENT | 21 | 7 | -14 |
| NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 27 | 14 | -13 |
| EQUIVALENCE | BACKWARD_ENTAILMENT | 20 | 12 | -8 |
| BACKWARD_ENTAILMENT | FORWARD_ENTAILMENT | 11 | 3 | -8 |
| NEGATIVE_OTHER | EQUIVALENCE | 17 | 10 | -7 |
| NEGATIVE_OTHER | FORWARD_ENTAILMENT | 15 | 10 | -5 |
| BACKWARD_ENTAILMENT | EQUIVALENCE | 10 | 8 | -2 |
| BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 16 | 15 | -1 |
| FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | 4 | 3 | -1 |

## Largest increases in confusion pairs

| Gold | Predicted | Baseline | Optimized | Change |
|---|---|---|---|---|
| EQUIVALENCE | NEGATIVE_OTHER | 16 | 34 | 18 |
| FORWARD_ENTAILMENT | NEGATIVE_OTHER | 11 | 19 | 8 |
| FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | 4 | 3 | -1 |
| BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 16 | 15 | -1 |
| BACKWARD_ENTAILMENT | EQUIVALENCE | 10 | 8 | -2 |
| NEGATIVE_OTHER | FORWARD_ENTAILMENT | 15 | 10 | -5 |
| NEGATIVE_OTHER | EQUIVALENCE | 17 | 10 | -7 |
| BACKWARD_ENTAILMENT | FORWARD_ENTAILMENT | 11 | 3 | -8 |
| EQUIVALENCE | BACKWARD_ENTAILMENT | 20 | 12 | -8 |
| NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 27 | 14 | -13 |

