"""Defines project exception types."""


class RagError(Exception):
    """Base exception for the project."""


class AgentError(RagError):
    """Raised when an agent fails while running."""


class ValidationError(RagError):
    """Raised when LLM output fails validation."""


class LLMError(RagError):
    """Raised when a language model request fails."""


class RetrievalError(RagError):
    """Raised when retrieval fails."""


class StateError(RagError):
    """Raised when an invalid state update is attempted."""


class RetryLimitExceeded(RagError):
    """Raised when a retry or step limit is reached."""
