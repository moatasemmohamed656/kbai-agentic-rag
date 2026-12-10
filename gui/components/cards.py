"""Render reusable GUI cards and errors."""

import streamlit as st

from core.state import EvidenceChunk


def render_citation_card(chunk: EvidenceChunk) -> None:
    """Render one cited evidence chunk."""
    excerpt = chunk.text[:500]
    if len(chunk.text) > 500:
        excerpt += "..."
    with st.container(border=True):
        st.markdown(f"**Document:** {chunk.doc_name}")
        st.markdown(f"**Page:** {chunk.page if chunk.page is not None else 'N/A'}")
        st.markdown(f"**Chunk ID:** {chunk.chunk_id}")
        st.markdown(f"**Score:** {chunk.score:.3f}")
        st.write(excerpt)


def render_error(message: str) -> None:
    """Render an error message."""
    st.error(message)
