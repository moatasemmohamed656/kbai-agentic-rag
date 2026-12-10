# NLI semantic verifier

Semantic support checking for the Verifier, backed by a ModernBERT checkpoint
fine-tuned on SemEval-2027 Task 2 (DiCo-NLI Track 1). The project that produced
the checkpoint lives in [`semeval-2027-dico-nli/`](../semeval-2027-dico-nli).

## Why

The evaluation rubric defines faithfulness as citation membership: "this checks
citation membership, not whether the cited text semantically entails the
answer." The NLI verifier adds the missing semantic layer. Every answer claim is
paired with the evidence sentences that could support it, and the four-way
directional prediction is mapped to a support verdict:

| Prediction (premise = evidence, hypothesis = claim) | Verdict |
|---|---|
| `FORWARD_ENTAILMENT` / `EQUIVALENCE` | the evidence entails the claim |
| `BACKWARD_ENTAILMENT` | only the claim entails the evidence (the claim over-states it) |
| `NEGATIVE_OTHER` | the evidence does not support the claim |

Claims with no confident decision are reported as *uncertain* and never force a
revision.

## How it is wired

- `agents/nli_verifier.py` — sentence splitter, evidence-unit ranking (the best
  overlapping sentences of the cited chunks), model wrapper, and
  `NliSupportReport`.
- `agents/verifier.py` — the Verifier runs the semantic check after the
  deterministic citation check. In `enforce` mode a confident unsupported claim
  returns `revise` before the LLM is called; in `advisory` mode the report is
  attached to `verification.semantic_check` and added to the LLM verification
  prompt.
- `evaluation/metrics.py` — `semantic_faithfulness` scores whether the evidence
  entails every claim; `evaluation/runner.py` records it next to the existing
  citation faithfulness metric.

| Setting | Default | Meaning |
|---|---|---|
| `nli_verifier_enabled` | `True` | run the semantic check on document-grounded answers |
| `nli_verifier_action` | `advisory` | `advisory` reports; `enforce` can return `revise` |
| `nli_model_name` | `sayfeldinn/modernbert-base-dico-nli-optimized` | Hugging Face repo id or local path |
| `nli_confidence_threshold` | `0.55` | minimum confidence for a claim-level decision |

The model is optional: if `transformers`/`torch` are missing or the model cannot
be loaded, the Verifier falls back to the LLM check and records the reason.

## Evaluation on this project's own corpus

`evaluation/nli_support_eval.py` builds 55 claim-evidence cases from
`evaluation/datasets/questions.json` and `data/documents` (20 positives: the
expected answer against its expected document; 35 negatives: the same answers
against unrelated documents, and answers with altered numbers, times or month
names) and writes `data/eval/nli_support_report*.json`.

| Checkpoint | Positive support | Negative rejection | Accuracy |
|---|---:|---:|---:|
| `modernbert-base-dico-nli-optimized` (phrase-level) | 0.75 | 0.40 | 0.53 |
| `modernbert-base-rag-support` (retrained on synthetic sentence pairs) | 0.15 | 1.00 | 0.69 |
| `modernbert-base-rag-support-domain-adapted` (continued from the phrase model) | 0.10 | 1.00 | 0.67 |

**The measured conclusion is a domain gap.** The phrase-level checkpoint accepts
most paraphrased answers but also accepts most value-altered and unrelated
pairs; both synthetic adaptations learn the construction rules of the generated
data (strict subset ⇒ supported, any other difference ⇒ not supported) and
become uniformly strict, rejecting 85–90% of true positives. The higher accuracy
of the strict checkpoints is an artefact of the 35:20 negative-to-positive ratio,
not of better verification: they would force revisions on correct answers in
`enforce` mode.

Because of this, the shipped default is `advisory`: the semantic report informs
the LLM verifier and the Agent Activity screen, but it does not override the
LLM's decision. `enforce` is available for a checkpoint that passes the harness.

Reports: `data/eval/nli_support_report.json` (phrase checkpoint),
`data/eval/nli_support_report_rag_support.json` (retrained from `ModernBERT-base`)
and `data/eval/nli_support_report_domain_adapted.json` (continued from the
phrase checkpoint).

### Why sentence-level units

Whole 800-character chunks are far outside the phrase-level model's training
distribution: with chunk premises the same checkpoint labelled 46/55 cases
`EQUIVALENCE` (accuracy 0.42). Pairing claims with the best-matching evidence
*sentences* lifts the phrase checkpoint to 0.53 and is the unit the checker
expects.

## Reproducing the adaptation attempt

`nli_support/build_support_data.py` derives reciprocal equivalence, shortened
claim (forward/backward) and negative pairs from the 16 training documents
(1,188 pairs), holding out 4 documents for validation (306 pairs), and
`nli_support/train_config*.json` reuses the fine-tuning pipeline in
`semeval-2027-dico-nli/src/train.py`:

```shell
python nli_support/build_support_data.py
python -m src.train --config nli_support/train_config.json ...
```

See [`nli_support/README.md`](../nli_support/README.md) for the exact commands,
data composition and training results. These artefacts are kept so the next
iteration can improve the data (real paraphrase positives are the identified
missing ingredient) instead of rebuilding the pipeline.

## Model card

The phrase-level checkpoint is published at
[sayfeldinn/modernbert-base-dico-nli-optimized](https://huggingface.co/sayfeldinn/modernbert-base-dico-nli-optimized)
(see also the baseline and the research project in
[`semeval-2027-dico-nli/`](../semeval-2027-dico-nli)).

## Tests

```shell
python -m pytest tests/test_nli_verifier.py
```

The suite covers claim splitting, evidence-unit ranking, the support mapping
(`pass` / `revise` / `retrieve_more`, uncertainty below threshold), the
enforce/advisory wiring, and graceful fallback when the model is unavailable.
