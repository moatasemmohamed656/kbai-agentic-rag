"""Provide a Google Gemini text and JSON client."""

import os
from typing import Any, Protocol

from core.errors import LLMError
from core.validation import parse_json_object


class GeminiClientProtocol(Protocol):
    """Describe the generation and usage interfaces shared by Gemini clients."""

    @property
    def token_usage(self) -> dict[str, int] | None: ...

    def generate_text(self, prompt: str, system_instruction: str | None = None) -> str: ...

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]: ...

    def complete(self, prompt: str) -> str: ...


class GeminiClient:
    """Generate text and JSON with the Gemini Developer API."""

    def __init__(self, model_name: str, api_key: str | None = None, client: Any | None = None) -> None:
        """Create a client, optionally using an injected SDK-compatible client."""
        self.model_name = model_name
        self._token_usage: dict[str, int] | None = None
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
            self._record_token_usage(getattr(response, "usage_metadata", None))
        except Exception as error:
            message = str(error)
            if "429" in message or "RESOURCE_EXHAUSTED" in message.upper():
                raise LLMError(message) from None
            raise LLMError("Gemini API request failed.") from None
        if not isinstance(text, str) or not text.strip():
            raise LLMError("Gemini API returned an empty response.")
        return text.strip()

    @property
    def token_usage(self) -> dict[str, int] | None:
        """Return accumulated SDK token counts when the response exposes them."""
        return self._token_usage.copy() if self._token_usage is not None else None

    def _record_token_usage(self, metadata: Any) -> None:
        """Accumulate the token counters exposed by the Gemini SDK response."""
        if metadata is None:
            return
        fields = {
            "prompt_tokens": "prompt_token_count",
            "response_tokens": "candidates_token_count",
            "total_tokens": "total_token_count",
        }
        counts: dict[str, int] = {}
        for output_name, source_name in fields.items():
            value = (
                metadata.get(source_name)
                if isinstance(metadata, dict)
                else getattr(metadata, source_name, None)
            )
            if isinstance(value, int) and not isinstance(value, bool):
                counts[output_name] = value
        if counts:
            if self._token_usage is None:
                self._token_usage = {}
            for name, value in counts.items():
                self._token_usage[name] = self._token_usage.get(name, 0) + value

    def generate_json(self, prompt: str, system_instruction: str | None = None) -> dict[str, Any]:
        """Generate and parse a JSON object."""
        return parse_json_object(self.generate_text(prompt, system_instruction))

    def complete(self, prompt: str) -> str:
        """Provide the completion interface used by existing agents."""
        return self.generate_text(prompt)
