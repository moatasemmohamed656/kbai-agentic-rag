"""Define input and model-output validation utilities."""

import json
import re
from typing import Any, Sequence

from core.errors import ValidationError

_JSON_FENCE = re.compile(r"^```json\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object, optionally wrapped in a JSON code fence."""
    if not isinstance(raw, str):
        raise ValidationError("Model output must be text.")
    text = raw.strip()
    fenced_match = _JSON_FENCE.fullmatch(text)
    if fenced_match is not None:
        text = fenced_match.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValidationError(f"Model output is not valid JSON: {error.msg}.") from error
    if not isinstance(data, dict):
        raise ValidationError("Model output must be a JSON object.")
    return data


def require_keys(data: dict[str, Any], keys: Sequence[str]) -> None:
    """Raise a validation error listing missing required object keys."""
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValidationError(f"Missing required key(s): {', '.join(missing)}.")
