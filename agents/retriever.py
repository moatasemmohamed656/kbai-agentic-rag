"""Retriever agent: executes semantic, keyword, or hybrid retrieval."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from core.base_agent import AgentResult, BaseAgent
from core.errors import RetrievalError
from core.state import AgentState, EvidenceChunk
from rag.retrieval.fusion import validate_retrieval_params


class SearchBackend(Protocol):
    """Minimal search interface required by RetrieverAgent."""

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        fusion_method: str = "weighted",
    ) -> list[EvidenceChunk]: ...


SearchCallable = Callable[..., Sequence[EvidenceChunk | dict[str, Any]]]


class RetrieverAgent(BaseAgent):
    """Executes retrieval for pending or planned queries and returns candidate chunks.

    Does not mutate AgentState directly. Moves ran queries from `pending_queries`
    into `executed_queries`, increments `retrieval_attempts`, and returns
    deduplicated ranked `candidates` through AgentResult.output.
    """

    name = "retriever"

    def __init__(
        self,
        index: SearchBackend | None = None,
        *,
        search_fn: SearchCallable | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.6,
        fusion_method: str = "weighted",
        max_candidates: int = 20,
    ) -> None:
        validate_retrieval_params(
            mode=mode, top_k=top_k, alpha=alpha, fusion_method=fusion_method
        )
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates <= 0:
            raise RetrievalError("max_candidates must be a positive integer.")

        self._index = index
        self._search_fn = search_fn
        self.top_k = top_k
        self.mode = mode
        self.alpha = alpha
        self.fusion_method = fusion_method
        self.max_candidates = max_candidates

    def run(self, state: AgentState) -> AgentResult:
        """Retrieve ranked evidence chunks for pending queries or question targets."""
        if self._index is None and self._search_fn is None:
            raise RetrievalError("RetrieverAgent has no index or search_fn configured.")

        queries = self._select_queries(state)
        if not queries:
            return AgentResult(
                agent_name=self.name,
                output={
                    "candidates": list(state.candidates),
                    "retrieval_attempts": state.retrieval_attempts + 1,
                    "pending_queries": [],
                    "executed_queries": list(state.executed_queries),
                },
                decision_summary="retry needed: no non-empty queries available to retrieve.",
            )

        newly_retrieved: list[EvidenceChunk] = []
        for query in queries:
            results = self._run_single_search(query)
            newly_retrieved.extend(results)

        merged_candidates = self._merge_candidates(
            existing=state.candidates,
            incoming=newly_retrieved,
            limit=max(self.max_candidates, self.top_k),
        )
        updated_executed = self._append_executed(state.executed_queries, queries)

        output = {
            "candidates": merged_candidates,
            "retrieval_attempts": state.retrieval_attempts + 1,
            "executed_queries": updated_executed,
            "pending_queries": [],
        }

        summary = self._build_decision_summary(
            queries=queries,
            new_count=len(newly_retrieved),
            total_count=len(merged_candidates),
        )
        return AgentResult(
            agent_name=self.name,
            output=output,
            decision_summary=summary,
        )

    def _select_queries(self, state: AgentState) -> list[str]:
        """Select non-empty deduplicated queries to execute in this retrieval round."""
        candidates: list[str] = []
        if state.pending_queries:
            candidates = list(state.pending_queries)
        elif state.subquestions:
            candidates = list(state.subquestions)
        elif state.resolved_question:
            candidates = [state.resolved_question]
        elif state.question:
            candidates = [state.question]

        seen: set[str] = set()
        cleaned: list[str] = []
        for q in candidates:
            if not isinstance(q, str):
                continue
            trimmed = " ".join(q.split())
            if not trimmed:
                continue
            key = trimmed.casefold()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(trimmed)
        return cleaned

    def _run_single_search(self, query: str) -> list[EvidenceChunk]:
        """Execute a single query through the configured index or search callable."""
        if self._search_fn is not None:
            raw = self._search_fn(
                query=query,
                top_k=self.top_k,
                mode=self.mode,
                alpha=self.alpha,
                fusion_method=self.fusion_method,
            )
            return [self._coerce_chunk(item) for item in raw]

        assert self._index is not None
        return list(
            self._index.search(
                query,
                top_k=self.top_k,
                mode=self.mode,
                alpha=self.alpha,
                fusion_method=self.fusion_method,
            )
        )

    @staticmethod
    def _coerce_chunk(item: EvidenceChunk | dict[str, Any]) -> EvidenceChunk:
        """Convert dict tool results or EvidenceChunk objects into EvidenceChunk."""
        if isinstance(item, EvidenceChunk):
            return item
        if isinstance(item, dict):
            return EvidenceChunk(
                chunk_id=str(item["chunk_id"]),
                doc_id=str(item["doc_id"]),
                doc_name=str(item["doc_name"]),
                page=item.get("page"),
                text=str(item["text"]),
                score=float(item.get("score", 0.0)),
            )
        raise RetrievalError(f"Unsupported retrieval result item type: {type(item).__name__}")

    @staticmethod
    def _merge_candidates(
        *,
        existing: Sequence[EvidenceChunk],
        incoming: Sequence[EvidenceChunk],
        limit: int,
    ) -> list[EvidenceChunk]:
        """Deduplicate chunks by chunk_id, keeping highest score and sorting descending."""
        best: dict[str, EvidenceChunk] = {}
        for chunk in list(existing) + list(incoming):
            prev = best.get(chunk.chunk_id)
            if prev is None or chunk.score > prev.score:
                best[chunk.chunk_id] = chunk

        ranked = sorted(
            best.values(),
            key=lambda c: (-float(c.score), c.chunk_id),
        )
        return ranked[:limit]

    @staticmethod
    def _append_executed(existing: Sequence[str], newly_run: Sequence[str]) -> list[str]:
        """Append newly run queries to executed_queries without duplicates."""
        result = list(existing)
        seen = {" ".join(q.split()).casefold() for q in result}
        for q in newly_run:
            key = q.casefold()
            if key not in seen:
                seen.add(key)
                result.append(q)
        return result

    def _build_decision_summary(
        self,
        *,
        queries: list[str],
        new_count: int,
        total_count: int,
    ) -> str:
        plural = "y" if len(queries) == 1 else "ies"
        if new_count > 0:
            return (
                f"evidence found: retrieved {new_count} candidate(s) across "
                f"{len(queries)} quer{plural} (total {total_count}, mode={self.mode})."
            )
        if total_count > 0:
            return (
                f"retry needed: 0 new candidates for {len(queries)} quer{plural} "
                f"(kept {total_count} prior candidate(s), mode={self.mode})."
            )
        return f"no evidence: 0 candidates found for {len(queries)} quer{plural} (mode={self.mode})."
