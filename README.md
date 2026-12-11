# KBAI Agentic RAG
An agentic retrieval-augmented generation project for knowledge-base intelligence.

## Run the GUI

From the repository root, install dependencies and set your Gemini API key in `.env`
(copy `.env.example` to `.env` and replace the placeholder), then run:

```shell
pip install -r requirements.txt
python -m streamlit run gui/app.py
```

`app/services.py` contains temporary in-memory stubs for the knowledge base and evaluation services.
