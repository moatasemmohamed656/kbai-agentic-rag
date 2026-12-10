"""Provide service adapters for the graphical interface."""

from pathlib import Path
from typing import Any

from app.container import build_supervisor
from config.settings import Settings, load_settings
from core.events import EventLog
from core.state import AgentState


def validate_upload(filename: str, content: bytes) -> str | None:
    """Validate an uploaded PDF or text file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        return "Only PDF and TXT files are supported."
    if not content:
        return "The uploaded file is empty."
    if suffix == ".txt":
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return "Text files must use UTF-8 encoding."
        if not text.strip():
            return "Text files cannot contain only whitespace."
    return None


def events_to_dicts(events: EventLog) -> list[dict[str, Any]]:
    """Convert execution events to dictionaries."""
    return events.to_dicts()


class ChatService:
    """Run chat questions through the configured Supervisor."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Create a chat service for the supplied settings."""
        self.settings = settings or load_settings()
        self._supervisor = build_supervisor(self.settings)

    def ask(self, session_id: str, question: str, history: list[dict[str, str]]) -> tuple[AgentState, EventLog]:
        """Run one question and return its state and execution events."""
        state = AgentState(session_id=session_id, question=question, chat_history=list(history))
        return self._supervisor.run(state)


class KnowledgeBaseService:
    """TEMPORARY in-memory knowledge-base stub for the GUI."""

    def __init__(self) -> None:
        """Create an empty in-memory document collection."""
        self._documents: dict[str, dict[str, Any]] = {}

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all stored document records."""
        return list(self._documents.values())

    def add_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Store a document record without processing its content."""
        document = {
            "name": filename,
            "status": "uploaded (not indexed)",
            "page_count": 0,
            "chunk_count": 0,
            "size_bytes": len(content),
        }
        self._documents[filename] = document
        return document

    def remove_document(self, name: str) -> None:
        """Remove a stored document by name."""
        self._documents.pop(name, None)

    def rebuild_index(self, settings: Settings) -> dict[str, int]:
        """Mark stored documents indexed and return document and chunk counts."""
        del settings
        for document in self._documents.values():
            document["status"] = "indexed (stub)"
        return self.counts()

    def counts(self) -> dict[str, int]:
        """Return the document and chunk totals."""
        return {
            "documents": len(self._documents),
            "chunks": sum(document["chunk_count"] for document in self._documents.values()),
        }


class EvaluationService:
    """TEMPORARY evaluation stub until an evaluation runner is available."""

    connected: bool = False

    def run_comparison(self, settings: Settings) -> list[dict[str, Any]]:
        """Return no comparisons while evaluation is not connected."""
        del settings
        return []
