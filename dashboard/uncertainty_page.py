"""Page 6: Uncertainty Quantification, Calibration & Selective Prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.experiments import _load_saved_results
from dashboard.theme import plotly_dark_layout, render_card
from src.evaluation import EVAL_SCENARIOS
from src.selective_prediction import calibrate_abstention_threshold, evaluate_coverage_risk
from src.uncertainty import compute_calibration_metrics, predictive_entropy


def render_uncertainty_page() -> None:
    st.title("Uncertainty, Calibration & Selective Prediction")
    st.caption(
        "Model confidence (predicted probability) is NOT equivalent to signal reliability. "
        "This page analyses calibration error and risk–coverage trade-offs for safe abstention."
    )

    st.info(
        "**Key Distinction:** A classifier can output high probability (e.g., 0.92) even on corrupted or "
        "imputed inputs. Reliability-aware decision making therefore combines technical Signal Quality Assessment "
        "(Page 4) with calibrated predictive uncertainty (this page)."
    )

    bench = _load_saved_results()
    if bench is None:
        st.warning("Run a subject-independent experiment on Page 5 first to analyse uncertainty and coverage.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        model_name = st.selectbox("Model", list(bench["oof_probas"].keys()))
    with c2:
        scen_name = st.selectbox("Missing-Modality Scenario", list(EVAL_SCENARIOS.keys()))
    with c3:
        target_risk = st.slider("Target Validation Selective Risk", 0.05, 0.50, 0.20, 0.05)

    y_true = np.array(bench["oof_y_true"], dtype=np.int64)
    probs = np.array(bench["oof_probas"][model_name][scen_name], dtype=np.float64)
    classes = [int(c) for c in bench["classes"]]

    cal = compute_calibration_metrics(y_true, probs, classes)
    ent = predictive_entropy(probs, normalise=True)
    cal_thr = calibrate_abstention_threshold(y_true, probs, classes, target_risk=target_risk)
    curve_df = pd.DataFrame(cal_thr["curve"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_card("ECE (10 bins)", f"{cal.ece:.4f}", "Lower is better calibrated")
    with m2:
        render_card("Brier Score", f"{cal.brier_score:.4f}", "Proper scoring rule")
    with m3:
        render_card("Mean Entropy", f"{float(np.mean(ent)):.3f}", "Normalised [0, 1]")
    with m4:
        render_card("Calibrated Threshold", f"{cal_thr['threshold']:.2f}", f"Cov: {cal_thr['val_coverage']*100:.1f}%")

    st.caption(cal_thr["note"])

    col_left, col_right = st.columns(2)
    with col_left:
        fig_rc = go.Figure()
        fig_rc.add_trace(
            go.Scatter(
                x=curve_df["coverage"],
                y=curve_df["selective_risk"],
                mode="lines+markers",
                name="Selective Risk",
                line=dict(color="#38bdf8", width=2),
            )
        )
        fig_rc.update_xaxes(title_text="Prediction Coverage")
        fig_rc.update_yaxes(title_text="Selective Risk (1 - Accuracy)")
        st.plotly_chart(plotly_dark_layout(fig_rc, title="Risk vs. Coverage Curve", height=320), use_container_width=True)

    with col_right:
        fig_rel = go.Figure()
        fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="#64748b")))
        fig_rel.add_trace(
            go.Bar(
                x=cal.bin_confidences,
                y=cal.bin_accuracies,
                name="Empirical Accuracy",
                marker_color="#14b8a6",
                width=0.07,
            )
        )
        fig_rel.update_xaxes(title_text="Mean Predicted Confidence")
        fig_rel.update_yaxes(title_text="Empirical Accuracy")
        st.plotly_chart(plotly_dark_layout(fig_rel, title="Reliability Diagram", height=320), use_container_width=True)

    st.subheader("Coverage, Selective Risk & Abstention Frequency Table")
    st.dataframe(curve_df.round(4), use_container_width=True, hide_index=True)
