# Member 5: Reranker Agent

File: `agents/reranker.py` (class `RerankerAgent`, `name = "reranker"`).
Tests: `tests/test_agents/test_reranker.py`.

## Contract (see `docs/agent_contracts.md`)

| | |
|---|---|
| Reads | `candidates`, `question`; also `resolved_question` and `subquestions` when present |
| Writes | `ranked_evidence: list[EvidenceChunk]` (nothing else) |
| Decision values | `Evidence ranked ...`, `Insufficient candidates ...` |
| Failure | `candidates` is not a list/tuple -> `ValidationError`, which `BaseAgent.execute()` turns into an error result |

The agent never mutates `AgentState`. The Supervisor applies the output with `AgentState.merge()`.

Every returned chunk is `dataclasses.replace(candidate, score=relevance)`. `chunk_id`, `doc_id`, `doc_name`, `page` and `text` are untouched. Only `score` changes: it becomes the reranker's relevance score in `[0, 1]`, replacing the retriever's score.

## Ranking algorithm

Relevance is computed per candidate against the main query (`resolved_question`, else `question`) and each sub-question (max 4). Document statistics (IDF, average length) come from the candidate pool.

1. **BM25** (k1=1.2, b=0.75) over stemmed content terms, divided by its per-term ceiling so it lies in `[0, 1)`. Weight 0.40.
2. **IDF-weighted coverage**: share of query terms present. A missing term still earns partial credit if a chunk word is a near-miss (character-bigram Dice >= 0.75), which handles typos and inflections the stemmer misses. Weight 0.35.
3. **Phrase match**: share of adjacent query-term pairs that are also adjacent in the chunk. Skipped for one-word queries. Weight 0.20.
4. **Document-name match**: share of query terms found in `doc_name`. Skipped when there is no name. Weight 0.05.

Weights are renormalised over the features that apply. The best of the main query score and `0.9 x` each sub-question score is kept, so a chunk that answers only one part of a compound question survives.

5. **Retriever prior** (bonus, not a weight): the retriever's score is min-max scaled over the pool and added as `lex + 0.15 * prior * gate * (1 - lex)`, where `gate = min(1, lex / 0.25)`. It nudges ties toward the retriever's (possibly vector-based) preference, never lowers a score, and is **zero when a chunk has no lexical match**, so it cannot promote an irrelevant chunk.
6. **Optional `scorer`**: any object with `score(question, texts) -> list[float]` (cross-encoder, embedding similarity, LLM judge). Result is clamped to `[0, 1]` and blended `0.7 * lexical + 0.3 * scorer`. A raising or malformed scorer is ignored and lexical scoring is used.

### Selection

1. Drop invalid candidates (not an `EvidenceChunk`, blank `chunk_id`, blank/non-string `text`) and repeated `chunk_id`s (first wins).
2. Sort by relevance (ties: retriever score, then original order).
3. If the best score is below `min_score` (0.10) return `[]` with "Insufficient candidates" so the Grader/Supervisor can retry retrieval.
4. Keep chunks scoring at least `max(min_score, 0.30 x best)`, skip chunks whose content-word Jaccard overlap with an already-kept chunk is >= 0.85, and stop at `top_k` (default 5).

If no usable question exists (blank, or only stopwords), the agent keeps the retriever order and scores unchanged rather than inventing relevance, and says so in `decision_summary`.

## Configuration

`RerankerAgent(top_k=5, min_score=0.10, relative_cutoff=0.30, duplicate_threshold=0.85, scorer=None)`. Invalid values raise `ValueError` at construction.

## Usage

```python
from agents.reranker import RerankerAgent
result = RerankerAgent().execute(state)       # AgentResult
state.merge(result.output)                    # Supervisor does this
```

## Limitations

- No built-in embedding model (`rag/embeddings.py` is still empty), so true synonym matching ("car" vs "automobile") needs an injected `scorer`. Without one, semantic signal only reaches the ranking through the retriever prior, and only for chunks with some lexical overlap.
- IDF is computed over the candidate pool, so with very few candidates (<5) term weighting is nearly flat.
- Stemming is intentionally light (English suffixes, Arabic article). Other languages rely on exact tokens and the fuzzy fallback.
- Weights and thresholds were set by hand on small examples, not tuned on a labelled evaluation set.
- Has its own small stopword list and normalizer (deliberately not imported from `query_rewriter.py`), so it does not break if another member changes their module.
