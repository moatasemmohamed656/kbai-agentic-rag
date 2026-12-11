"""Construct the configured Gemini client when credentials are available."""

import os

from config.settings import Settings
from llm.client import GeminiClient

_PLACEHOLDER_KEYS = {"your-gemini-api-key-here", "your-api-key-here", "changeme"}


def make_llm_client(settings: Settings) -> GeminiClient | None:
    """Return a Gemini client using only GEMINI_API_KEY, or None when unset."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key is None or not api_key.strip() or api_key.strip().lower() in _PLACEHOLDER_KEYS:
        return None
    return GeminiClient(model_name=settings.llm_model_name, api_key=api_key)
