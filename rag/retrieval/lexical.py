"""Manual BM25 and TF-IDF lexical retrieval implementations."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from core.errors import ValidationError
from rag.ingestion.chunker import DocumentChunk

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercased Unicode word tokens."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.casefold())


class BM25Retriever:
    """Manual Okapi BM25 index over DocumentChunk objects."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.chunks = list(chunks)
        self._num_docs = len(self.chunks)
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        total_length = 0
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            total_length += doc_len
            for term in tf:
                self._df[term] += 1

        self._avgdl = total_length / self._num_docs if self._num_docs > 0 else 0.0

        for term, df in self._df.items():
            # BM25+ / Lucene-style positive IDF smoothing
            self._idf[term] = math.log(
                1.0 + (self._num_docs - df + 0.5) / (df + 0.5)
            )

    def score_query(self, query: str) -> list[float]:
        """Compute BM25 score for every chunk given a query string."""
        if not self.chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens or self._avgdl == 0.0:
            return [0.0] * self._num_docs

        unique_query_terms = list(dict.fromkeys(query_tokens))
        scores: list[float] = []

        for idx in range(self._num_docs):
            doc_len = self._doc_lengths[idx]
            if doc_len == 0:
                scores.append(0.0)
                continue

            tf_map = self._doc_term_freqs[idx]
            score = 0.0
            norm_factor = self.k1 * (1.0 - self.b + self.b * (doc_len / self._avgdl))

            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + norm_factor
                score += idf * (numerator / denominator)

            scores.append(score)

        return scores

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[DocumentChunk, float]]:
        """Return Top-K matching chunks with positive BM25 scores."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValidationError("top_k must be a positive integer.")

        if not self.chunks or not query or not query.strip():
            return []

        scores = self.score_query(query)
        positive_indices = [idx for idx, score in enumerate(scores) if score > 0.0]
        if not positive_indices:
            return []

        ranked = sorted(positive_indices, key=lambda idx: (-scores[idx], idx))[:top_k]
        return [(self.chunks[idx], float(scores[idx])) for idx in ranked]


class TFIDFRetriever:
    """Manual TF-IDF retriever using log-scaled TF, smooth IDF, and cosine similarity."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self._num_docs = len(self.chunks)
        self._idf: dict[str, float] = {}
        self._doc_vectors: list[dict[str, float]] = []
        self._doc_norms: list[float] = []

        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        tokenized_docs = [tokenize(chunk.text) for chunk in self.chunks]
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):
                df[term] += 1

        for term, doc_freq in df.items():
            self._idf[term] = math.log((1.0 + self._num_docs) / (1.0 + doc_freq)) + 1.0

        for tokens in tokenized_docs:
            if not tokens:
                self._doc_vectors.append({})
                self._doc_norms.append(0.0)
                continue
            tf = Counter(tokens)
            vec = {
                term: (1.0 + math.log(count)) * self._idf[term]
                for term, count in tf.items()
            }
            norm = math.sqrt(sum(val * val for val in vec.values()))
            self._doc_vectors.append(vec)
            self._doc_norms.append(norm)

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[DocumentChunk, float]]:
        """Return Top-K chunks with positive TF-IDF cosine similarity."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValidationError("top_k must be a positive integer.")

        if not self.chunks or not query or not query.strip():
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        q_vec = {
            term: (1.0 + math.log(count)) * self._idf[term]
            for term, count in q_tf.items()
            if term in self._idf
        }
        if not q_vec:
            return []

        q_norm = math.sqrt(sum(val * val for val in q_vec.values()))
        if q_norm == 0.0:
            return []

        scored: list[tuple[int, float]] = []
        for idx, (d_vec, d_norm) in enumerate(zip(self._doc_vectors, self._doc_norms)):
            if d_norm == 0.0:
                continue
            dot = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            if dot > 0.0:
                scored.append((idx, dot / (q_norm * d_norm)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return [(self.chunks[idx], float(score)) for idx, score in scored[:top_k]]
