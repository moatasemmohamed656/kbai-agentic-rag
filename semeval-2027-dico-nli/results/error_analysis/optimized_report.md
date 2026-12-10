# Error analysis — optimized

## Headline metrics

| Metric | Value |
|---|---:|
| Weighted F1 | 0.7868 |
| SoftCons | 0.8123 |
| HardCons | 0.7581 |
| Macro F1 | 0.7638 |
| Accuracy | 0.7818 |

## Confusion pairs

| Gold | Predicted | Count | Mean confidence |
|---|---|---|---|
| EQUIVALENCE | NEGATIVE_OTHER | 34 | 0.8886351185294118 |
| FORWARD_ENTAILMENT | NEGATIVE_OTHER | 19 | 0.9344201952631579 |
| BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 15 | 0.9119752493333333 |
| NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 14 | 0.8089409892857143 |
| EQUIVALENCE | BACKWARD_ENTAILMENT | 12 | 0.8531876583333333 |
| NEGATIVE_OTHER | EQUIVALENCE | 10 | 0.9099933329999998 |
| NEGATIVE_OTHER | FORWARD_ENTAILMENT | 10 | 0.840845477 |
| FORWARD_ENTAILMENT | EQUIVALENCE | 9 | 0.9395833966666667 |
| BACKWARD_ENTAILMENT | EQUIVALENCE | 8 | 0.9053975675 |
| EQUIVALENCE | FORWARD_ENTAILMENT | 7 | 0.9916269728571429 |
| BACKWARD_ENTAILMENT | FORWARD_ENTAILMENT | 3 | 0.8907619200000001 |
| FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | 3 | 0.9779305533333332 |

## Error types

| Error type | Count |
|---|---:|
| NEG / reversible confusion | 102 |
| equivalence / entailment confusion | 36 |
| direction flip | 6 |

## Surface categories (heuristic)

| Category | Count |
|---|---:|
| other | 57 |
| low lexical overlap | 45 |
| number/time | 20 |
| high lexical overlap | 15 |
| quantifier/scope | 6 |
| contrast | 1 |

## Most confident errors

| Text 1 | Text 2 | Gold | Predicted | Confidence | Type |
|---|---|---|---|---|---|
| Rabbi Ovadia Yosef | Ovadia Yosef | EQUIVALENCE | FORWARD_ENTAILMENT | 1.0 | equivalence / entailment confusion |
| A ginger and white cat | A orange and white cat | EQUIVALENCE | NEGATIVE_OTHER | 0.9999999 | NEG / reversible confusion |
| A woman | An adult female | EQUIVALENCE | BACKWARD_ENTAILMENT | 0.99999976 | equivalence / entailment confusion |
| A orange and white cat | A ginger and white cat | EQUIVALENCE | NEGATIVE_OTHER | 0.99999976 | NEG / reversible confusion |
| in a field of green grass | of grassy field | EQUIVALENCE | FORWARD_ENTAILMENT | 0.99999976 | equivalence / entailment confusion |
| Couple | Two people | EQUIVALENCE | FORWARD_ENTAILMENT | 0.9999995 | equivalence / entailment confusion |
| in Belgian coach crash | in Belgian bus crash | EQUIVALENCE | NEGATIVE_OTHER | 0.9999994 | NEG / reversible confusion |
| in Belgian bus crash | in Belgian coach crash | EQUIVALENCE | NEGATIVE_OTHER | 0.99999917 | NEG / reversible confusion |
| at the train station | at the station | FORWARD_ENTAILMENT | EQUIVALENCE | 0.9999989 | equivalence / entailment confusion |
| a candy bar | a chocolate bar | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 0.9999976 | NEG / reversible confusion |
| with a big necklace | with a black top and a necklace | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 0.999997 | NEG / reversible confusion |
| Rafa Nadal | ailing Nadal | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 0.9999964 | NEG / reversible confusion |
| ailing Nadal | Rafa Nadal | FORWARD_ENTAILMENT | NEGATIVE_OTHER | 0.9999964 | NEG / reversible confusion |
| Opens | begins operation | NEGATIVE_OTHER | EQUIVALENCE | 0.9999944 | NEG / reversible confusion |
| Ovadia Yosef | Rabbi Ovadia Yosef | EQUIVALENCE | BACKWARD_ENTAILMENT | 0.9999876 | equivalence / entailment confusion |
| as his security adviser | as national security adviser | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 0.99998724 | NEG / reversible confusion |
| A brownish and white dog | A small orange and white dog | BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 0.99998677 | NEG / reversible confusion |
| as national security adviser | as his security adviser | FORWARD_ENTAILMENT | NEGATIVE_OTHER | 0.9999863 | NEG / reversible confusion |
| $ 200 million | 200 million USD | EQUIVALENCE | BACKWARD_ENTAILMENT | 0.999984 | equivalence / entailment confusion |
| a black and white photo | a monochrome photograph | EQUIVALENCE | NEGATIVE_OTHER | 0.9999819 | NEG / reversible confusion |

## Reversible-pair outcomes

| Pair outcome | Count |
|---|---:|
| both correct | 210 |
| inconsistent and wrong | 28 |
| one correct | 24 |
| soft-consistent but wrong | 15 |

Reversible pairs analysed: **277**; soft-consistent: **81.2%**; hard-correct: **75.8%**.
