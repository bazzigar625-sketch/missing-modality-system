"""Page 7: Experiment & Decision History (SQLite-backed)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.history_db import clear_history, fetch_history


def render_history_page() -> None:
    st.title("Experiment & Decision History")
    st.caption("Persistent SQLite log of simulations, reliability outcomes, and ML benchmarks.")

    c1, c2 = st.columns([3, 1])
    with c1:
        limit = st.slider("Max Records to Display", 10, 500, 100, 10)
    with c2:
        if st.button("Clear History"):
            clear_history()
            st.success("History cleared.")
            st.rerun()

    rows = fetch_history(limit=limit)
    if not rows:
        st.info("No experiment or simulation events recorded yet.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export History as CSV",
        data=csv_bytes,
        file_name="experiment_history.csv",
        mime="text/csv",
    )
