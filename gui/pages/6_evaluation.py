"""Render comparison results from the evaluation service."""

import streamlit as st

from core.errors import RagError


def render() -> None:
    """Render evaluation connectivity and comparison results."""
    st.header("Evaluation")
    evaluation = st.session_state.evaluation
    if not evaluation.connected:
        st.info("The evaluation runner is not connected yet.")

    if st.button("Run comparison"):
        try:
            st.session_state.eval_results = evaluation.run_comparison(st.session_state.settings)
        except (OSError, RagError, RuntimeError, ValueError) as exc:
            st.error(str(exc))

    results = st.session_state.eval_results
    if not results:
        st.caption("No results yet.")
        return

    st.dataframe(
        [
            {
                "mode": result.get("mode"),
                "question": result.get("question"),
                "passed": result.get("passed"),
            }
            for result in results
        ],
        use_container_width=True,
    )
    for result in results:
        if not result.get("passed"):
            mode = result.get("mode", "Unknown mode")
            question = result.get("question", "Unknown question")
            with st.expander(f"{mode}: {question}"):
                st.write("Expected:", result.get("expected"))
                st.write("Actual:", result.get("actual"))
