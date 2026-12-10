# Agent contracts

Agents return an `AgentResult` and must not mutate `AgentState` directly. Only the Supervisor applies an agent's `output` through `AgentState.merge()`.

## Router

- Responsibility: classify the request route.
- Reads from state: `question`, `chat_history`.
- Writes to state: `route: str`, `complexity: str`.
- Possible decision values: `general`, `knowledge`, `clarification`; `simple`, `complex`.
- Failure behavior: returns an error result for Supervisor handling.

## Planner

- Responsibility: decompose complex knowledge requests.
- Reads from state: `question`, `route`, `complexity`.
- Writes to state: `subquestions: list[str]`.
- Possible decision values: plan required, direct retrieval.
- Failure behavior: returns an error result; Supervisor stops or selects a fallback.

## Query Rewriter

- Responsibility: resolve follow-up references and propose retrieval queries for the question or subquestions.
- Reads from state: `question`, `subquestions`, `executed_queries`, `chat_history`, `grading["missing_information"]`.
- Writes to state: `resolved_question: str`, `pending_queries: list[str]`.
- Does not write `executed_queries`. The Retriever moves queries from `pending_queries` to `executed_queries` after running them.
- Possible decision values: initial queries generated, reformulated after failure, no new query (exhausted).
- Failure behavior: never returns an error for LLM failure. It falls back to a deterministic keyword rewrite and reports `via fallback` in the decision summary.

## Retriever

- Responsibility: retrieve candidate evidence.
- Reads from state: `question`, `subquestions`, `executed_queries`, `retrieval_attempts`.
- Writes to state: `candidates: list[EvidenceChunk]`, `retrieval_attempts: int`.
- Possible decision values: evidence found, no evidence, retry needed.
- Failure behavior: returns an error result; Supervisor may retry or end retrieval.

## Reranker

- Responsibility: rank retrieved candidate evidence.
- Reads from state: `question`, `candidates`.
- Writes to state: `ranked_evidence: list[EvidenceChunk]`.
- Possible decision values: evidence ranked, insufficient candidates.
- Failure behavior: returns an error result; Supervisor handles fallback.

## Grader

- Responsibility: assess whether evidence answers the request.
- Reads from state: `question`, `ranked_evidence`.
- Writes to state: `grading: dict[str, Any]`.
- Possible decision values: accepted, insufficient, retry retrieval.
- Failure behavior: returns an error result; Supervisor ends or retries by policy.

## Generator

- Responsibility: draft an answer grounded in accepted evidence.
- Reads from state: `question`, `ranked_evidence`, `grading`, `chat_history`.
- Writes to state: `answer: str`, `citations: list[str]`.
- Possible decision values: answer generated, clarification needed.
- Failure behavior: returns an error result; Supervisor marks failure or retries.

## Verifier

- Responsibility: verify answer support and citation coverage.
- Reads from state: `question`, `answer`, `citations`, `ranked_evidence`.
- Writes to state: `verification: dict[str, Any]`.
- Possible decision values: verified, unsupported, revise.
- Semantic check: when enabled, every answer claim is paired with the best-matching evidence sentences and classified by the fine-tuned DiCo-NLI model (see `docs/nli_verifier.md`). The report is stored under `verification.semantic_check`; with `nli_verifier_action=enforce` a confident unsupported claim returns `revise` before the LLM check runs.
- Failure behavior: returns an error result; Supervisor selects terminal status.

## Supervisor

- Responsibility: select agents, apply successful outputs, and control retries.
- Reads from state: all `AgentState` fields and execution events.
- Writes to state: all valid output fields through `AgentState.merge()`, `final_status: str`.
- Possible decision values: continue, retry, answered, insufficient evidence, clarification, failed.
- Failure behavior: records the error and assigns a terminal status.
