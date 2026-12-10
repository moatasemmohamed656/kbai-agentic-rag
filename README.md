# KBAI Agentic RAG
An agentic retrieval-augmented generation project for knowledge-base intelligence.

## Run the GUI

From the repository root, run:

```shell
python -m streamlit run gui/app.py
```

`app/services.py` contains temporary in-memory stubs for the knowledge base and evaluation services.

## NLI semantic verifier

The Verifier includes an optional semantic support check backed by a ModernBERT
checkpoint fine-tuned on SemEval-2027 Task 2 (DiCo-NLI). It pairs answer claims
with the best-matching evidence sentences, reports a claim-level entailment
verdict next to the citation check, and feeds the LLM verification prompt. See
[docs/nli_verifier.md](docs/nli_verifier.md); the model, its evaluation and the
research project behind it are in
[semeval-2027-dico-nli/](semeval-2027-dico-nli/).

```shell
# optional: install the model runtime for the semantic check
pip install -r requirements.txt
```
