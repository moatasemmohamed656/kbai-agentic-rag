# Verifier support-model adaptation

This folder contains the attempt to adapt the phrase-level DiCo-NLI checkpoint
(see [`semeval-2027-dico-nli/`](../semeval-2027-dico-nli)) into a sentence-level
semantic support checker for the Verifier. It is the reproducible pipeline
behind the evaluation in [`docs/nli_verifier.md`](../docs/nli_verifier.md).

## Data

`build_support_data.py` reads the 20 policy documents in `data/documents` and
splits them by document (seed 42): 16 training documents, 4 validation documents
(`attendance_policy`, `course_load`, `registration_deadlines`,
`withdrawal_refunds`).

For every usable sentence it derives:

| Pair type | Construction | Label |
|---|---|---|
| equivalence | the sentence against itself, emitted as a reciprocal pair | `EQUIVALENCE` |
| shorten | the sentence against a clause/phrase-reduced version | `FORWARD_ENTAILMENT` / `BACKWARD_ENTAILMENT` |
| sibling | the sentence against another sentence of the same document | `NEGATIVE_OTHER` |
| cross-document | the sentence against a sentence of another document | `NEGATIVE_OTHER` |
| value swap | the sentence against a version with changed numbers, times or months | `NEGATIVE_OTHER` |

```shell
python nli_support/build_support_data.py
```

writes `nli_support/data/{train,dev}.csv` (valid as both training CSV and
reference CSV) and `summary.json`:

- train: 16 documents, 220 sentences, 1,188 rows (440 equivalence, 158 forward,
  158 backward, 432 negative);
- dev: 4 documents, 61 sentences, 306 rows.

The shortened pairs are constructed so the full sentence entails the shortened
claim and not the other way round, which keeps the directional labels honest.

## Training

Both runs reuse `semeval-2027-dico-nli/src/train.py` and the shared CUDA
environment. Run them from the `semeval-2027-dico-nli/` checkout:

```shell
python -m src.train \
  --config ../nli_support/train_config.json \
  --train-csv ../nli_support/data/train.csv \
  --val-csv ../nli_support/data/dev.csv \
  --train-reference ../nli_support/data/dev.csv \
  --output-dir results/rag_support \
  --model-dir models/modernbert-base-rag-support --save-model
```

`train_config_domain_adapted.json` continues from the phrase-level checkpoint
instead of the base model (`model_name` points at
`models/modernbert-base-optimized`, so download that checkpoint first, see
[`semeval-2027-dico-nli/README.md`](../semeval-2027-dico-nli/README.md)), with a
lower learning rate (2e-5) and two epochs.

| Run | Start | LR | Epochs | Synthetic val weighted F1 |
|---|---|---:|---:|---:|
| `rag-support` | `answerdotai/ModernBERT-base` | 3e-5 | 4 | 1.00 |
| `rag-support-domain-adapted` | phrase-level DiCo-NLI checkpoint | 2e-5 | 2 | 1.00 |

Both reach a perfect score on the synthetic validation split, which shows the
generated rules are learnable but says little about real claim checking — that
is what `evaluation/nli_support_eval.py` measures.

## Evaluation and findings

```shell
python -m evaluation.nli_support_eval \
  --model models/modernbert-base-rag-support \
  --output data/eval/nli_support_report_rag_support.json
```

Results are summarised in [`docs/nli_verifier.md`](../docs/nli_verifier.md): the
phrase-level checkpoint accepts paraphrases but is too permissive, while both
synthetic adaptations become uniformly strict and reject most true positives.
The identified missing ingredient is real paraphrase positives (human-written
answers against their source sentences) at a scale that can outweigh the
synthetic construction patterns. The data builder, harness and configs in this
folder are the starting point for that iteration.

## Files

| Path | Purpose |
|---|---|
| `build_support_data.py` | build the document-split training data |
| `train_config.json` | fine-tune from `ModernBERT-base` |
| `train_config_domain_adapted.json` | continue from the phrase-level checkpoint |
| `data/` | generated CSVs and summary (committed for reproducibility) |
