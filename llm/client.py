"""Provide a Google Gemini text and JSON client."""

import os
from typing import Any

from core.errors import LLMError
from core.validation import parse_json_object


class GeminiClient:
    """Generate text and JSON with the Gemini Developer API."""

    def __init__(self, model_name: str, api_key: str | None = None, client: Any | None = None) -> None:
        """Create a client, optionally using an injected SDK-compatible client."""
        self.model_name = model_name
        if client is not None:
            self._client = client
            return

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise LLMError("GEMINI_API_KEY is required to use Gemini.")
        try:
            from google import genai
        except ImportError as error:
            raise LLMError("Install google-genai to use Gemini.") from error
        try:
            self._client = genai.Client(api_key=resolved_key)
        except Exception:
            raise LLMError("Gemini client initialization failed.") from None

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str:
        """Generate and return non-empty text."""
        request: dict[str, Any] = {"model": self.model_name, "contents": prompt}
        if system_instruction is not None:
            request["config"] = {"system_instruction": system_instruction}
        try:
            response = self._client.models.generate_content(**request)
            text = response.text
        except Exception:
            raise LLMError("Gemini API request failed.") from None
        if not isinstance(text, str) or not text.strip():
            raise LLMError("Gemini API returned an empty response.")
        return text.strip()

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
        """Generate and parse a JSON object."""
        return parse_json_object(self.generate_text(prompt, system_instruction))

    def complete(self, prompt: str) -> str:
        """Provide the completion interface used by existing agents."""
        return self.generate_text(prompt)
