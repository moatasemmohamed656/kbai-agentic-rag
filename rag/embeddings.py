"""Embedding provider abstractions and pretrained SentenceTransformer wrapper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from typing import Protocol

from core.errors import RetrievalError

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingProvider(Protocol):
    """Minimal embedding interface used by indexing and retrieval."""

    model_name: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Lazy-loading pretrained embedding model backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str | None = None,
        local_files_only: bool = False,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._local_files_only = local_files_only
        self._batch_size = batch_size
        self._model = None

    def _get_model(self):
        if self._model is None:
            # Avoid importing TensorFlow/Keras inside transformers when PyTorch is used.
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_TORCH", "1")
            os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RetrievalError(
                    "sentence-transformers is required for SentenceTransformerEmbedder."
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise RetrievalError(
                    f"Failed to import sentence-transformers: {exc}"
                ) from exc

            try:
                kwargs: dict[str, object] = {}
                if self._device is not None:
                    kwargs["device"] = self._device
                if self._local_files_only:
                    kwargs["local_files_only"] = True
                self._model = SentenceTransformer(self.model_name, **kwargs)
            except Exception as exc:  # noqa: BLE001
                raise RetrievalError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a sequence of texts into dense embedding vectors."""
        items = list(texts)
        if not items:
            return []

        model = self._get_model()
        try:
            vectors = model.encode(
                items,
                batch_size=self._batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(f"Embedding generation failed: {exc}") from exc

        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Encode a single query string into a dense embedding vector."""
        if not text or not text.strip():
            return []
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else []


class CallableEmbedder:
    """Adapts a plain batch-encoding callable to the EmbeddingProvider protocol."""

    def __init__(
        self,
        encode_fn: Callable[[Sequence[str]], list[list[float]]],
        model_name: str = "custom-callable",
    ) -> None:
        self._encode_fn = encode_fn
        self.model_name = model_name

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        return [[float(x) for x in vec] for vec in self._encode_fn(items)]

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            return []
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else []
