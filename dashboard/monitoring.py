"""Page 2: Signal Monitoring (Offline Dataset Playback)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.state import get_active_window_context
from dashboard.theme import plotly_dark_layout, quality_badge_html
from src.data_loader import WESAD_LABEL_NAMES
from src.preprocessing import preprocess_acc, preprocess_ecg, preprocess_ppg


def _plot_1d(sig: np.ndarray, fs: float, title: str, color: str, y_label: str) -> go.Figure:
    t = np.arange(len(sig)) / max(fs, 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", line=dict(color=color, width=1.4), name=title))
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text=y_label)
    return plotly_dark_layout(fig, title=title, height=240)


def render_monitoring_page() -> None:
    st.title("Signal Monitoring — Offline Dataset Playback")
    st.caption("Synchronised multimodal inspection (no live hardware connectivity claimed).")

    ctx = get_active_window_context()
    windows = ctx["windows"]
    if not windows:
        st.warning("No dataset loaded. Please place WESAD in `data/raw/WESAD/` (see `data/README.md`).")
        return

    rec = ctx["recording"]
    sim_res = ctx["sim_result"]
    win = sim_res.window
    sqa = ctx["quality_reports"]

    # Window selector & metadata bar
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        idx = st.slider(
            "Playback Window Index",
            min_value=0,
            max_value=len(windows) - 1,
            value=min(st.session_state["selected_window_idx"], len(windows) - 1),
        )
        st.session_state["selected_window_idx"] = idx
    with c2:
        st.metric("Subject", win.subject_id)
    with c3:
        lbl_txt = WESAD_LABEL_NAMES.get(win.label, "Unlabeled") if win.label is not None else "Unlabeled"
        st.metric("Window Label", lbl_txt)
    with c4:
        st.metric("Time Span", f"{win.start_sec:.1f}–{win.end_sec:.1f}s")

    show_filtered = st.toggle("Show Bandpass-Filtered Signals", value=True)

    # ECG
    st.markdown(
        f"**ECG** ({win.fs.get('ecg', 0):.0f} Hz) &nbsp; {quality_badge_html(sqa['ecg'].status)} &nbsp; "
        f"`Condition: {sim_res.conditions['ecg'].value}`",
        unsafe_allow_html=True,
    )
    if win.ecg is not None:
        sig_to_plot = win.ecg
        if show_filtered:
            prep = preprocess_ecg(win.ecg, win.fs["ecg"])
            if prep.filtered is not None:
                sig_to_plot = prep.filtered
        st.plotly_chart(_plot_1d(sig_to_plot, win.fs["ecg"], "ECG Waveform", "#38bdf8", "Amplitude"), use_container_width=True)
    else:
        st.error("ECG waveform is unavailable (missing or disabled in simulator).")

    # PPG
    st.markdown(
        f"**PPG / BVP** ({win.fs.get('ppg', 0):.0f} Hz) &nbsp; {quality_badge_html(sqa['ppg'].status)} &nbsp; "
        f"`Condition: {sim_res.conditions['ppg'].value}`",
        unsafe_allow_html=True,
    )
    if win.ppg is not None:
        sig_to_plot = win.ppg
        if show_filtered:
            prep = preprocess_ppg(win.ppg, win.fs["ppg"])
            if prep.filtered is not None:
                sig_to_plot = prep.filtered
        st.plotly_chart(_plot_1d(sig_to_plot, win.fs["ppg"], "PPG / BVP Waveform", "#14b8a6", "BVP"), use_container_width=True)
    else:
        st.error("PPG/BVP waveform is unavailable (missing or disabled in simulator).")

    # Accelerometer X, Y, Z
    st.markdown(
        f"**Accelerometer** ({win.fs.get('acc', 0):.0f} Hz, {rec.acc_source}) &nbsp; {quality_badge_html(sqa['acc'].status)} &nbsp; "
        f"`Condition: {sim_res.conditions['acc'].value}`",
        unsafe_allow_html=True,
    )
    if win.acc is not None:
        acc_plot = win.acc
        if show_filtered:
            prep = preprocess_acc(win.acc, win.fs["acc"])
            if prep.filtered is not None:
                acc_plot = prep.filtered
        t_acc = np.arange(len(acc_plot)) / max(win.fs["acc"], 1.0)
        fig = go.Figure()
        for axis_idx, (name, color) in enumerate([("X", "#38bdf8"), ("Y", "#2dd4bf"), ("Z", "#a78bfa")]):
            fig.add_trace(go.Scatter(x=t_acc, y=acc_plot[:, axis_idx], mode="lines", name=name, line=dict(color=color, width=1.3)))
        fig.update_xaxes(title_text="Time (s)")
        fig.update_yaxes(title_text="Acceleration")
        st.plotly_chart(plotly_dark_layout(fig, title="3-Axis Accelerometer (X, Y, Z)", height=260), use_container_width=True)
    else:
        st.error("Accelerometer stream is unavailable (missing or disabled in simulator).")
