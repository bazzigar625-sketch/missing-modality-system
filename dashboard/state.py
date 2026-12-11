"""Shared Streamlit session state management for dataset playback and simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.data_loader import (
    SubjectRecording,
    get_dataset_status,
    load_bidmc_record,
    load_wesad_subject,
)
from src.missing_modality import (
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.preprocessing import SynchronisedWindow, segment_multimodal_recording
from src.reliability import ReliabilityAssessment, ReliabilityPolicy, assess_reliability
from src.signal_quality import ModalityQualityReport, assess_window_quality


def ensure_session_defaults() -> None:
    if "sim_config" not in st.session_state:
        st.session_state["sim_config"] = SimulationConfig()
    if "window_sec" not in st.session_state:
        st.session_state["window_sec"] = 10.0
    if "window_overlap" not in st.session_state:
        st.session_state["window_overlap"] = 0.5
    if "selected_window_idx" not in st.session_state:
        st.session_state["selected_window_idx"] = 0
    if "reliability_policy" not in st.session_state:
        st.session_state["reliability_policy"] = ReliabilityPolicy()
    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = None


@st.cache_data(show_spinner=False)
def cached_load_wesad_windows(
    subject_id: str,
    wesad_root: str = "data/raw/WESAD",
    window_sec: float = 10.0,
    overlap: float = 0.5,
    max_duration_sec: float = 600.0,
) -> tuple[SubjectRecording, List[SynchronisedWindow]]:
    rec = load_wesad_subject(
        Path(wesad_root) / subject_id,
        acc_source="wrist",
        max_duration_sec=max_duration_sec,
    )
    windows = segment_multimodal_recording(
        rec, window_sec=window_sec, overlap=overlap, valid_labels=(1, 2, 3)
    )
    return rec, windows


@st.cache_data(show_spinner=False)
def cached_load_bidmc_windows(
    record_name: str,
    bidmc_root: str = "data/raw/BIDMC",
    window_sec: float = 10.0,
    overlap: float = 0.5,
) -> tuple[SubjectRecording, List[SynchronisedWindow]]:
    rec = load_bidmc_record(record_name, data_dir=bidmc_root)
    windows = segment_multimodal_recording(
        rec, window_sec=window_sec, overlap=overlap, valid_labels=()
    )
    return rec, windows


def get_active_window_context() -> Dict[str, Any]:
    """Return active genuine window, simulated window, SQA reports, and reliability assessment."""
    ensure_session_defaults()
    status = get_dataset_status("data/raw")
    rec: Optional[SubjectRecording] = None
    windows: List[SynchronisedWindow] = []

    if status["wesad_available"]:
        subj = st.session_state.get("selected_subject", status["wesad_subjects"][0])
        if subj not in status["wesad_subjects"]:
            subj = status["wesad_subjects"][0]
        rec, windows = cached_load_wesad_windows(
            subj,
            window_sec=st.session_state["window_sec"],
            overlap=st.session_state["window_overlap"],
        )
    elif status["bidmc_available"]:
        rec_name = st.session_state.get("selected_subject", status["bidmc_records"][0])
        if rec_name not in status["bidmc_records"]:
            rec_name = status["bidmc_records"][0]
        rec, windows = cached_load_bidmc_windows(
            rec_name,
            window_sec=st.session_state["window_sec"],
            overlap=st.session_state["window_overlap"],
        )

    if not windows:
        return {
            "dataset_status": status,
            "recording": rec,
            "windows": [],
            "genuine_window": None,
            "sim_result": None,
            "quality_reports": None,
            "reliability": None,
        }

    idx = min(st.session_state["selected_window_idx"], len(windows) - 1)
    genuine_win = windows[idx]
    sim_cfg: SimulationConfig = st.session_state["sim_config"]
    sim_res = simulate_missing_and_degradation(genuine_win, sim_cfg)
    sqa = assess_window_quality(sim_res.window)
    rel = assess_reliability(sqa, probabilities=None, policy=st.session_state["reliability_policy"])

    return {
        "dataset_status": status,
        "recording": rec,
        "windows": windows,
        "genuine_window": genuine_win,
        "sim_result": sim_res,
        "quality_reports": sqa,
        "reliability": rel,
    }
