"""Define the Streamlit graphical user interface application."""

import importlib
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(ROOT):
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.services import ChatService, EvaluationService, KnowledgeBaseService
from config.settings import load_settings

PAGES: dict[str, str] = {
    "Knowledge Base": "gui.pages.1_knowledge_base",
    "Chat": "gui.pages.2_chat",
    "Sources": "gui.pages.3_sources",
    "Agent Activity": "gui.pages.4_agent_activity",
    "Retrieval Settings": "gui.pages.5_retrieval_settings",
    "Evaluation": "gui.pages.6_evaluation",
}


def init_session_state() -> None:
    """Initialize the state shared by GUI screens."""
    settings = load_settings()
    st.session_state.setdefault("settings", settings)
    st.session_state.setdefault("session_id", uuid4().hex)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_state", None)
    st.session_state.setdefault("last_events", None)
    st.session_state.setdefault("needs_rebuild", False)
    st.session_state.setdefault("eval_results", [])
    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBaseService(settings=st.session_state.settings)
    if "chat" not in st.session_state:
        st.session_state.chat = ChatService(
            st.session_state.settings,
            knowledge_base=st.session_state.kb,
        )
    st.session_state.setdefault("evaluation", EvaluationService())


def main() -> None:
    """Render the selected GUI screen."""
    st.set_page_config(page_title="KBAI Agentic RAG", layout="wide")
    init_session_state()
    choice = st.sidebar.radio("Screen", list(PAGES), key="screen")
    importlib.import_module(PAGES[choice]).render()


main()
