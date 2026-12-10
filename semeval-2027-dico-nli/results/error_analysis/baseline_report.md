# Error analysis — baseline

## Headline metrics

| Metric | Value |
|---|---:|
| Weighted F1 | 0.7036 |
| SoftCons | 0.7942 |
| HardCons | 0.7040 |
| Macro F1 | 0.6784 |
| Accuracy | 0.7076 |

## Confusion pairs

| Gold | Predicted | Count | Mean confidence |
|---|---|---|---|
| NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 27 | 0.6535493555555555 |
| FORWARD_ENTAILMENT | EQUIVALENCE | 25 | 0.6536078996000001 |
| EQUIVALENCE | FORWARD_ENTAILMENT | 21 | 0.6545477604761905 |
| EQUIVALENCE | BACKWARD_ENTAILMENT | 20 | 0.6287672025 |
| NEGATIVE_OTHER | EQUIVALENCE | 17 | 0.7273039423529412 |
| EQUIVALENCE | NEGATIVE_OTHER | 16 | 0.608181344375 |
| BACKWARD_ENTAILMENT | NEGATIVE_OTHER | 16 | 0.59761479875 |
| NEGATIVE_OTHER | FORWARD_ENTAILMENT | 15 | 0.6522121 |
| FORWARD_ENTAILMENT | NEGATIVE_OTHER | 11 | 0.6019969327272727 |
| BACKWARD_ENTAILMENT | FORWARD_ENTAILMENT | 11 | 0.6521910872727272 |
| BACKWARD_ENTAILMENT | EQUIVALENCE | 10 | 0.781597981 |
| FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | 4 | 0.7627490349999999 |

## Error types

| Error type | Count |
|---|---:|
| NEG / reversible confusion | 102 |
| equivalence / entailment confusion | 76 |
| direction flip | 15 |

## Surface categories (heuristic)

| Category | Count |
|---|---:|
| other | 94 |
| low lexical overlap | 53 |
| number/time | 22 |
| high lexical overlap | 16 |
| quantifier/scope | 5 |
| contrast | 3 |

## Most confident errors

| Text 1 | Text 2 | Gold | Predicted | Confidence | Type |
|---|---|---|---|---|---|
| Saudis | Saudi Women | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | 0.992733 | direction flip |
| shaving | is carving | NEGATIVE_OTHER | EQUIVALENCE | 0.98916024 | NEG / reversible confusion |
| inside and black and white furry enclosure | inside a cow-schemed , fur-covered dome | BACKWARD_ENTAILMENT | EQUIVALENCE | 0.9860147 | equivalence / entailment confusion |
| to speak | to deliver statement | BACKWARD_ENTAILMENT | EQUIVALENCE | 0.9848488 | equivalence / entailment confusion |
| 's integration | to join | NEGATIVE_OTHER | EQUIVALENCE | 0.98397833 | NEG / reversible confusion |
| eat | having a meal | BACKWARD_ENTAILMENT | EQUIVALENCE | 0.98303694 | equivalence / entailment confusion |
| destroy | in destroying | BACKWARD_ENTAILMENT | EQUIVALENCE | 0.9822734 | equivalence / entailment confusion |
| to deliver statement | to speak | FORWARD_ENTAILMENT | EQUIVALENCE | 0.97199833 | equivalence / entailment confusion |
| while their dog | while a black dog | NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 0.97137445 | NEG / reversible confusion |
| Opens | begins operation | NEGATIVE_OTHER | EQUIVALENCE | 0.9683272 | NEG / reversible confusion |
| in a fenced area | in a gated yard | NEGATIVE_OTHER | EQUIVALENCE | 0.96823555 | NEG / reversible confusion |
| performs | to do | NEGATIVE_OTHER | EQUIVALENCE | 0.9526252 | NEG / reversible confusion |
| A woman | An adult female | EQUIVALENCE | BACKWARD_ENTAILMENT | 0.9442454 | equivalence / entailment confusion |
| the tracks | on a track | NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 0.94141084 | NEG / reversible confusion |
| two people | 2 | NEGATIVE_OTHER | FORWARD_ENTAILMENT | 0.9379193 | NEG / reversible confusion |
| 2 Turkish unions | Unions | NEGATIVE_OTHER | FORWARD_ENTAILMENT | 0.92499363 | NEG / reversible confusion |
| one | as one | NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 0.92062813 | NEG / reversible confusion |
| in West Bank | across West Bank | NEGATIVE_OTHER | BACKWARD_ENTAILMENT | 0.9203725 | NEG / reversible confusion |
| A woman and a man | a man and a woman | EQUIVALENCE | FORWARD_ENTAILMENT | 0.91955566 | equivalence / entailment confusion |
| its first memorial | remembered | FORWARD_ENTAILMENT | EQUIVALENCE | 0.91613823 | equivalence / entailment confusion |

## Reversible-pair outcomes

| Pair outcome | Count |
|---|---:|
| both correct | 195 |
| one correct | 30 |
| inconsistent and wrong | 27 |
| soft-consistent but wrong | 25 |

Reversible pairs analysed: **277**; soft-consistent: **79.4%**; hard-correct: **70.4%**.
