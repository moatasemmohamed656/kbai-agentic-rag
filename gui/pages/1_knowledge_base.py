"""Render the knowledge base page."""

import streamlit as st

from core.errors import RagError
from gui.components.cards import render_error
from app.services import validate_upload


def render() -> None:
    """Render document upload, status, and index controls."""
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Add uploaded files"):
        for uploaded_file in uploaded_files or []:
            content = uploaded_file.getvalue()
            error = validate_upload(uploaded_file.name, content)
            if error is not None:
                render_error(f"{uploaded_file.name}: {error}")
            else:
                try:
                    st.session_state.kb.add_document(uploaded_file.name, content)
                except (RagError, OSError) as exc:
                    render_error(f"{uploaded_file.name}: {exc}")
                else:
                    st.success(f"Added {uploaded_file.name}.")

    counts = st.session_state.kb.counts()
    metric_columns = st.columns(2)
    metric_columns[0].metric("Documents", counts["documents"])
    metric_columns[1].metric("Chunks", counts["chunks"])

    documents = st.session_state.kb.list_documents()
    if documents:
        st.dataframe(
            [
                {
                    "name": document["name"],
                    "status": document["status"],
                    "pages": document["page_count"],
                }
                for document in documents
            ],
            use_container_width=True,
        )
        for document in documents:
            name = document["name"]
            if st.button(f"Remove {name}", key=f"remove_{name}"):
                st.session_state.kb.remove_document(name)
                st.rerun()
    else:
        st.info("No documents yet.")

    if st.button("Build / rebuild index"):
        result = st.session_state.kb.rebuild_index(st.session_state.settings)
        st.success(f"Index rebuilt: {result['documents']} documents, {result['chunks']} chunks.")
