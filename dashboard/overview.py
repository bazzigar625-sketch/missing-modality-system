"""Page 1: System Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.state import get_active_window_context
from dashboard.theme import (
    plotly_dark_layout,
    quality_badge_html,
    reliability_badge_html,
    render_card,
)
from src.history_db import fetch_history


def render_overview_page() -> None:
    st.title("Missing-Modality Resilient Physiological Monitoring System")
    st.caption("Reliability-Aware Multimodal Decision-Making Research Prototype")

    st.markdown(
        '<div class="disclaimer-bar">'
        "<strong>Research Notice:</strong> This system is an academic research prototype for "
        "investigating missing-modality resilience and reliability-aware abstention. "
        "It is <strong>NOT</strong> a clinical diagnostic or treatment system."
        "</div>",
        unsafe_allow_html=True,
    )

    ctx = get_active_window_context()
    ds = ctx["dataset_status"]
    sqa = ctx["quality_reports"]
    rel = ctx["reliability"]

    # Top status cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if ds["wesad_available"]:
            render_card("Dataset Status", f"WESAD ({ds['wesad_subject_count']} subj)", "data/raw/WESAD")
        elif ds["bidmc_available"]:
            render_card("Dataset Status", f"BIDMC ({len(ds['bidmc_records'])} rec)", "ECG+PPG only")
        else:
            render_card("Dataset Status", "Not Loaded", "See data/README.md")

    with c2:
        if rel is not None:
            render_card(
                "Usable Modalities",
                f"{rel.usable_count} / 3",
                f"Completeness: {rel.completeness * 100:.1f}%",
            )
        else:
            render_card("Usable Modalities", "—", "No active recording")

    with c3:
        if rel is not None:
            render_card(
                "Mean Signal Quality",
                f"{rel.mean_quality_score:.2f}",
                "Heuristic SQI [0–1]",
            )
        else:
            render_card("Mean Signal Quality", "—", "No active recording")

    with c4:
        if rel is not None:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Reliability Assessment</div>
                    <div style="margin-top:6px;">{reliability_badge_html(rel.outcome)}</div>
                    <div class="metric-sub">Prediction permitted: {"Yes" if rel.prediction_permitted else "No (Abstain)"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_card("Reliability Assessment", "Unavailable", "Load dataset first")

    if not ds["wesad_available"] and not ds["bidmc_available"]:
        st.warning(
            "No physiological dataset found in `data/raw/`. "
            "Follow `data/README.md` to download and place **WESAD** into `data/raw/WESAD/S2/S2.pkl` ... "
            "This system strictly never fabricates physiological waveforms."
        )

    st.subheader("Current Modality Quality Snapshot")
    if sqa is not None:
        cols = st.columns(3)
        for col, mod in zip(cols, ("ecg", "ppg", "acc")):
            rep = sqa[mod]
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{mod.upper()}</div>
                        <div style="margin:6px 0;">{quality_badge_html(rep.status)} &nbsp; <strong>SQI: {rep.score:.2f}</strong></div>
                        <div class="metric-sub">Missing: {rep.missing_ratio * 100:.1f}%<br>{"; ".join(rep.reasons)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("Load a dataset recording to inspect per-modality signal quality.")

    st.subheader("Recent System & Experiment Events")
    events = fetch_history(limit=10)
    if events:
        df = pd.DataFrame(events)[
            ["timestamp_utc", "event_type", "dataset_source", "subject_id", "model_used", "outcome", "prediction"]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.caption("No logged events yet. Run a simulation or ML experiment to populate history.")
