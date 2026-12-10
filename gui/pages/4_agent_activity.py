"""Render execution events and safe decision summaries."""

import streamlit as st

from app.services import events_to_dicts


def render() -> None:
    """Render execution events and final workflow metrics."""
    st.header("Agent Activity")
    events = st.session_state.last_events
    if events is None:
        st.info("Run a question in the Chat screen first.")
        return

    event_rows = [
        {
            key: event.get(key)
            for key in ("step", "agent_name", "status", "duration_ms", "decision_summary", "error")
        }
        for event in events_to_dicts(events)
    ]
    st.dataframe(
        event_rows,
        column_order=["step", "agent_name", "status", "duration_ms", "decision_summary", "error"],
        use_container_width=True,
    )

    state = st.session_state.last_state
    if state is None:
        return
    metric_columns = st.columns(4)
    metric_columns[0].metric("Final route", state.route or "N/A")
    metric_columns[1].metric("Retrieval attempts", state.retrieval_attempts)
    metric_columns[2].metric("Grading status", state.grading.get("status", "N/A"))
    metric_columns[3].metric("Final status", state.final_status or "N/A")
