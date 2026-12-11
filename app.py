"""Main Streamlit application for the Missing-Modality Resilient Physiological Monitoring System."""

from __future__ import annotations

import streamlit as st

from dashboard.experiments import render_experiments_page
from dashboard.history import render_history_page
from dashboard.monitoring import render_monitoring_page
from dashboard.overview import render_overview_page
from dashboard.reliability_page import render_reliability_page
from dashboard.simulator import render_simulator_page
from dashboard.state import ensure_session_defaults
from dashboard.theme import inject_theme
from dashboard.uncertainty_page import render_uncertainty_page
from src.data_loader import get_dataset_status


st.set_page_config(
    page_title="Missing-Modality Resilient Physiological Monitoring",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
ensure_session_defaults()

PAGES = {
    "1. System Overview": render_overview_page,
    "2. Signal Monitoring": render_monitoring_page,
    "3. Missing Modality Simulator": render_simulator_page,
    "4. Reliability Assessment": render_reliability_page,
    "5. Model Experiments": render_experiments_page,
    "6. Uncertainty & Abstention": render_uncertainty_page,
    "7. Experiment History": render_history_page,
}

with st.sidebar:
    st.markdown("### Navigation")
    selected_page = st.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")

    st.divider()
    st.markdown("### Dataset Playback")
    ds = get_dataset_status("data/raw")
    if ds["wesad_available"]:
        st.success(f"WESAD: {ds['wesad_subject_count']} subject(s)")
        st.session_state["selected_subject"] = st.selectbox(
            "Active Subject",
            ds["wesad_subjects"],
            index=0,
        )
    elif ds["bidmc_available"]:
        st.info(f"BIDMC: {len(ds['bidmc_records'])} record(s) (ECG+PPG)")
        st.session_state["selected_subject"] = st.selectbox(
            "Active Record",
            ds["bidmc_records"],
            index=0,
        )
    else:
        st.warning("No dataset in `data/raw/`.")

    st.session_state["window_sec"] = st.select_slider(
        "Window Duration (s)", options=[5.0, 10.0, 15.0, 20.0, 30.0], value=10.0
    )
    st.session_state["window_overlap"] = st.select_slider(
        "Window Overlap", options=[0.0, 0.25, 0.5, 0.75], value=0.5
    )

    st.divider()
    st.caption("Academic research prototype. Not for clinical diagnosis.")

PAGES[selected_page]()
