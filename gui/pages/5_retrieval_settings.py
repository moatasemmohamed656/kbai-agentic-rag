"""Render and save retrieval settings."""

import streamlit as st

from app.services import ChatService
from config.settings import load_settings
from gui.components.cards import render_error


def render() -> None:
    """Render settings controls and apply validated updates."""
    st.header("Retrieval Settings")
    current_settings = st.session_state.settings
    top_k = st.number_input("Top-K", min_value=1, step=1, value=current_settings.top_k, key="top_k")
    retrieval_mode = st.selectbox(
        "Retrieval mode",
        ["semantic", "keyword", "hybrid"],
        index=["semantic", "keyword", "hybrid"].index(current_settings.retrieval_mode),
        key="retrieval_mode",
    )
    chunk_size = st.number_input(
        "Chunk size",
        min_value=1,
        step=50,
        value=current_settings.chunk_size,
        key="chunk_size",
    )
    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        step=10,
        value=current_settings.chunk_overlap,
        key="chunk_overlap",
    )

    if st.button("Save settings"):
        try:
            new_settings = load_settings(
                {
                    "top_k": top_k,
                    "retrieval_mode": retrieval_mode,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                }
            )
        except ValueError as exc:
            render_error(str(exc))
        else:
            if (
                new_settings.chunk_size,
                new_settings.chunk_overlap,
            ) != (
                current_settings.chunk_size,
                current_settings.chunk_overlap,
            ):
                st.session_state.needs_rebuild = True
            st.session_state.settings = new_settings
            st.session_state.chat = ChatService(
                new_settings,
                knowledge_base=st.session_state.kb,
            )
            st.success("Settings saved.")

    if st.session_state.needs_rebuild:
        st.warning("Chunking changed. Rebuild the index.")
        if st.button("Rebuild index now"):
            st.session_state.kb.rebuild_index(st.session_state.settings)
            st.session_state.needs_rebuild = False
