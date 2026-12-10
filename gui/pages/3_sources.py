"""Render citations from the most recent answer."""

import streamlit as st

from core.state import EvidenceChunk
from gui.components.cards import render_citation_card


def render() -> None:
    """Render cited source chunks or an explanation when unavailable."""
    st.header("Sources")
    state = st.session_state.last_state
    if state is None:
        st.info("Ask a question in the Chat screen first.")
        return
    if not state.citations:
        st.info("This answer has no document citations.")
        return

    chunks: dict[str, EvidenceChunk] = {
        chunk.chunk_id: chunk
        for chunk in [*state.ranked_evidence, *state.candidates]
    }
    for citation_id in state.citations:
        chunk = chunks.get(citation_id)
        if chunk is None:
            st.warning(f"Citation chunk not found: {citation_id}")
        else:
            render_citation_card(chunk)
