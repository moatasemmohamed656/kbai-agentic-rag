"""Render the Supervisor-backed chat page."""

from uuid import uuid4

import streamlit as st

from gui.components.cards import render_error


def _assistant_text(final_status: str | None, answer: str | None) -> str:
    """Return user-facing text for a Supervisor result."""
    if final_status == "answered":
        return answer or ""
    if final_status == "insufficient_evidence":
        return "The documents do not contain enough information to answer this question."
    if final_status == "clarification":
        return answer or "Could you clarify your question?"
    if final_status == "failed":
        return "Sorry, the system could not complete this request. Please try again."
    return answer or "No answer was produced."


def render() -> None:
    """Render conversation controls and messages."""
    st.header("Chat")
    new_column, clear_column = st.columns(2)
    if new_column.button("New conversation"):
        st.session_state.session_id = uuid4().hex
        st.session_state.messages = []
        st.session_state.last_state = None
        st.session_state.last_events = None
        st.rerun()
    if clear_column.button("Clear history"):
        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question")
    if question:
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        try:
            with st.spinner("Running agents..."):
                state, events = st.session_state.chat.ask(
                    st.session_state.session_id,
                    question,
                    history,
                )
        except Exception:
            render_error("Unable to get an answer. Please try again.")
            return

        st.session_state.last_state = state
        st.session_state.last_events = events
        answer = _assistant_text(state.final_status, state.answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
