"""Defines validated application settings."""

import math
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class Settings:
    """Stores validated application configuration."""

    top_k: int = 5
    retrieval_mode: str = "hybrid"
    chunk_size: int = 800
    chunk_overlap: int = 100
    context_budget_chars: int = 4000
    max_retrieval_rounds: int = 3
    max_verification_revisions: int = 2
    max_agent_retries: int = 1
    max_total_steps: int = 30
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model_name: str = "gemini-3.5-flash-lite"
    EVAL_MAX_QUESTIONS: int = 0
    EVAL_DELAY_SECONDS: float = 15.0

    def __post_init__(self) -> None:
        """Validate configuration values."""
        int_fields = {
            "top_k": self.top_k,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "context_budget_chars": self.context_budget_chars,
            "max_retrieval_rounds": self.max_retrieval_rounds,
            "max_verification_revisions": self.max_verification_revisions,
            "max_agent_retries": self.max_agent_retries,
            "max_total_steps": self.max_total_steps,
            "EVAL_MAX_QUESTIONS": self.EVAL_MAX_QUESTIONS,
        }
        for name, value in int_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and less than chunk_size.")
        if self.context_budget_chars < 1:
            raise ValueError("context_budget_chars must be at least 1.")
        if isinstance(self.EVAL_DELAY_SECONDS, bool) or not isinstance(
            self.EVAL_DELAY_SECONDS, (int, float)
        ):
            raise ValueError("EVAL_DELAY_SECONDS must be a number.")
        if self.EVAL_DELAY_SECONDS < 0:
            raise ValueError("EVAL_DELAY_SECONDS must be at least 0.")
        if not math.isfinite(float(self.EVAL_DELAY_SECONDS)):
            raise ValueError("EVAL_DELAY_SECONDS must be finite.")
        if self.EVAL_MAX_QUESTIONS < 0:
            raise ValueError("EVAL_MAX_QUESTIONS must be at least 0.")
        if self.retrieval_mode not in {"semantic", "keyword", "hybrid"}:
            raise ValueError("retrieval_mode must be semantic, keyword, or hybrid.")
        for name in ("max_retrieval_rounds", "max_verification_revisions", "max_agent_retries", "max_total_steps"):
            if int_fields[name] < 1:
                raise ValueError(f"{name} must be at least 1.")


def load_settings(overrides: dict[str, Any] | None = None) -> Settings:
    """Apply overrides and return validated settings."""
    values = asdict(Settings())
    provided = overrides or {}
    alias_values = dict(provided)
    if "eval_max_questions" in alias_values:
        alias_values["EVAL_MAX_QUESTIONS"] = alias_values.pop("eval_max_questions")
    if "eval_delay_seconds" in alias_values:
        alias_values["EVAL_DELAY_SECONDS"] = alias_values.pop("eval_delay_seconds")
    provided = alias_values
    valid_keys = {item.name for item in fields(Settings)}
    unknown_keys = set(provided) - valid_keys
    if unknown_keys:
        names = ", ".join(sorted(unknown_keys))
        raise ValueError(f"Unknown settings override(s): {names}")
    values.update(provided)
    return Settings(**values)
