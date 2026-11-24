"""Small shared UI pieces so every step looks the same."""

from __future__ import annotations

import streamlit as st

from src import state


def data_status() -> None:
    """One line in the sidebar showing what data is loaded."""
    with st.sidebar:
        if state.has_data():
            df = state.get_data()
            st.caption(f"Data: **{state.get_source()}** · {len(df):,} rows")
        else:
            st.caption("No data loaded yet")


def placeholder(step: int, title: str, owner: str, goal: str, todo: list[str]) -> None:
    """A starter page for a step a teammate will build."""
    st.title(f"Step {step}: {title}")
    st.info(f"**Coming next.** Owner: {owner}", icon=":material/construction:")
    st.markdown(f"**Goal:** {goal}")
    st.markdown("**To build:**")
    st.markdown("\n".join(f"- {item}" for item in todo))
    if state.has_data():
        df = state.get_data()
        st.caption(f"Data from step 1 is available here: {len(df):,} rows × {df.shape[1]} columns.")
    else:
        st.caption("No data loaded yet. Load it in step 1 to use it here.")
