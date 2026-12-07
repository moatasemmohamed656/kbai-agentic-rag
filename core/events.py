"""Defines execution event logging."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class ExecutionEvent:
    """Records one agent execution outcome."""

    step: int
    agent_name: str
    status: str
    decision_summary: str
    duration_ms: float
    started_at: str
    error: str | None = None


class EventLog:
    """Maintains ordered execution events."""

    def __init__(self) -> None:
        self._events: list[ExecutionEvent] = []

    def record(self, agent_name: str, status: str, decision_summary: str, duration_ms: float, error: str | None = None) -> ExecutionEvent:
        """Record and return the next execution event."""
        event = ExecutionEvent(len(self._events) + 1, agent_name, status, decision_summary, duration_ms, datetime.now(timezone.utc).isoformat(), error)
        self._events.append(event)
        return event

    @property
    def events(self) -> list[ExecutionEvent]:
        """Return a copy of the recorded events."""
        return self._events.copy()

    def to_dicts(self) -> list[dict[str, Any]]:
        """Return recorded events as plain dictionaries."""
        return [asdict(event) for event in self._events]

    def clear(self) -> None:
        """Remove all recorded events."""
        self._events.clear()
