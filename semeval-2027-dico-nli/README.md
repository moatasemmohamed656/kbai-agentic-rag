# ModernBERT-base for SemEval-2027 DiCo-NLI (Track 1, English)

Fine-tuning `answerdotai/ModernBERT-base` for four-way directional NLI on the
DiCo-NLI Track 1 English data.

## Project layout

```
data/raw/                     Official train/dev CSVs and references
data/processed/               Pair-disjoint internal HPO split
src/                          Data, training, HPO, metrics, plots, error analysis
notebooks/                    Executed Jupyter notebook deliverable
models/                       Saved baseline and optimized checkpoints
results/                      Metrics, histories, predictions, official scores
figures/                      Training curves, confusion matrices, comparison plots
paper/                        Methodology and experiment write-up
evaluation_functions/         Official DiCo-NLI scorer
```

## Environment

The project uses the CUDA-enabled PyTorch installation already present on the
machine, exposed through a lightweight virtual environment:

```bash
uv venv --python /home/sayfeldin/.venvs/dentex-infer/bin/python .venv
# .venv/lib/python3.14/site-packages/_reuse_dentex.pth points at the existing
# torch/CUDA installation to avoid a duplicate multi-gigabyte download.
uv pip install --python .venv/bin/python transformers scikit-learn pandas \
    matplotlib seaborn datasets nbconvert ipykernel
uv pip install --python .venv/bin/python --no-deps accelerate
```

The experiments were run with Python 3.14, PyTorch 2.15 (CUDA 13.2),
Transformers 5.27, and an NVIDIA RTX 3050 Ti Laptop GPU (4 GB).

## Reproduction

```bash
# 1. Create the pair-disjoint 85/15 internal HPO split
.venv/bin/python -m src.prepare_data

# 2. Train the starter-kit baseline on the full training set
.venv/bin/python -m src.train \
  --config results/baseline_config.json \
  --train-csv data/raw/dico_nli_train_track1_participant_labeled.csv \
  --dev-csv data/raw/dico_nli_dev_track1_participant_labeled.csv \
  --dev-reference data/raw/dico_nli_dev_track1_reference.csv \
  --output-dir results/baseline \
  --model-dir models/modernbert-base-baseline \
  --save-model --eval-dev-each-epoch

# 3. Run the balanced 12-trial HPO search (11 random + baseline)
systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block \
  .venv/bin/python -m src.hpo --n-random 11

# 4. Retrain the selected configuration on the full training set.
#    The HPO winner is optimization-sensitive at 1% warmup, so the final run
#    uses a 10% warmup stabilization; every searched hyperparameter is unchanged.
.venv/bin/python -m src.train \
  --config results/optimized_final_config.json \
  --train-csv data/raw/dico_nli_train_track1_participant_labeled.csv \
  --dev-csv data/raw/dico_nli_dev_track1_participant_labeled.csv \
  --dev-reference data/raw/dico_nli_dev_track1_reference.csv \
  --output-dir results/optimized \
  --model-dir models/modernbert-base-optimized \
  --save-model --eval-dev-each-epoch

# 4b. Baseline control with the same 10% warmup (attribution check)
.venv/bin/python -m src.train \
  --config results/baseline_warmup_config.json \
  --train-csv data/raw/dico_nli_train_track1_participant_labeled.csv \
  --dev-csv data/raw/dico_nli_dev_track1_participant_labeled.csv \
  --dev-reference data/raw/dico_nli_dev_track1_reference.csv \
  --output-dir results/baseline_warmup --eval-dev-each-epoch

# 5. Official scoring
.venv/bin/python -m evaluation_functions \
  --gold data/raw/dico_nli_dev_track1_reference.csv \
  --predictions results/baseline/predictions_dev.csv \
  --output-dir results/baseline/scores
.venv/bin/python -m evaluation_functions \
  --gold data/raw/dico_nli_dev_track1_reference.csv \
  --predictions results/optimized/predictions_dev.csv \
  --output-dir results/optimized/scores

# 6. Figures and error analysis
.venv/bin/python -m src.plots
.venv/bin/python -m src.error_analysis

# 7. Optimization-stability summary (seed/warmup sweep)
.venv/bin/python -m src.stability

# 8. Rebuild and execute the notebook, then regenerate the paper
.venv/bin/python -m src.build_notebook
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  notebooks/ModernBERT_Track1.ipynb --ExecutePreprocessor.kernel_name=modernbert-dico
.venv/bin/python -m src.build_paper
```

The seed/warmup sweep configs used in step 7 are
`results/seed_4{3,4,5}_config.json`,
`results/seed_42_warmup001_config.json`,
`results/warmup_seed_4{2,3}_config.json`, and
`results/baseline_warmup_config.json`. The final configuration is
`results/optimized_final_config.json` (the HPO winner from
`results/hpo/best_config.json` with `warmup_ratio: 0.1`).

## Key design choices

- **Text-only inputs.** Only `text1` and `text2` are tokenized. IDs, pair IDs and
  reverse-pair IDs are used after inference for scoring/bookkeeping only.
- **No reversal shortcuts.** Reversed pairs are treated as independent rows; no
  consistency loss, pair-level feature, or post-hoc reversal rule is used.
- **Untouched dev set.** HPO selects on a pair-disjoint 15% internal split; the
  official dev set is used once for the final before/after comparison.
- **Official metrics.** Weighted F1, SoftCons and HardCons come from the
  organizer-provided `evaluation_functions` scorer.

## Results

Official dev scores from the organizer-provided scorer:

| Model | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| Baseline (starter-kit defaults) | 0.7036 | 0.7942 | 0.7040 |
| Baseline control (same 10% warmup as optimized) | 0.6864 | 0.7798 | 0.6751 |
| Optimized (T11, 10% warmup) | **0.7868** | **0.8123** | **0.7581** |

The optimized configuration is `lr=1e-4`, effective batch 16, 3 epochs, weight
decay `1e-2`, dropout 0. Because this high-learning-rate/no-dropout setting is
optimization-sensitive at the default 1% warmup, the final run uses a 10% warmup.
All seed/warmup runs — including the non-converged ones — are reported in
`results/stability_summary.csv` and `figures/seed_stability.png`; the headline
score is a successful pre-registered run, not a variance-controlled expectation.

See `paper/modernbert_dico_nli.md`, `notebooks/ModernBERT_Track1.ipynb`, and
`figures/` for the full analysis.

## Model releases

The trained checkpoints are published on Hugging Face Hub (each ~575 MB, so
`models/` is regenerated with the training commands above rather than committed):

| Model | Repository |
|---|---|
| Optimized (T11 + 10% warmup, seed 42) | [`sayfeldinn/modernbert-base-dico-nli-optimized`](https://huggingface.co/sayfeldinn/modernbert-base-dico-nli-optimized) |
| Baseline (starter-kit defaults) | [`sayfeldinn/modernbert-base-dico-nli-baseline`](https://huggingface.co/sayfeldinn/modernbert-base-dico-nli-baseline) |

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "sayfeldinn/modernbert-base-dico-nli-optimized"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
```

To restore the local `models/` layout used by the commands above:

```shell
hf download sayfeldinn/modernbert-base-dico-nli-optimized --local-dir models/modernbert-base-optimized
hf download sayfeldinn/modernbert-base-dico-nli-baseline --local-dir models/modernbert-base-baseline
```

## KBAI integration

The optimized checkpoint is also wired into this repository as the semantic
support check of the Verifier agent: `agents/nli_verifier.py` pairs answer
claims with the best-matching evidence sentences and maps the directional
predictions to a support verdict. See `docs/nli_verifier.md` for the settings,
the harness (`evaluation/nli_support_eval.py`) and the measured results; the
domain-adaptation pipeline lives in `nli_support/`.
