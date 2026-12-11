"""Page 4: Detailed Reliability Assessment & Evidence Gating."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.state import get_active_window_context
from dashboard.theme import reliability_badge_html, render_card
from src.reliability import ReliabilityPolicy


def render_reliability_page() -> None:
    st.title("Reliability Assessment & Evidence Gating")
    st.caption(
        "Signal quality and prediction confidence are evaluated separately. "
        "A confident model output never overrides missing or corrupted sensor evidence."
    )

    with st.expander("Configure Reliability Policy Thresholds", expanded=False):
        pol: ReliabilityPolicy = st.session_state["reliability_policy"]
        c1, c2, c3 = st.columns(3)
        with c1:
            min_mods = st.slider("Min Usable Modalities", 1, 3, int(pol.min_usable_modalities))
            req_cardiac = st.checkbox("Require Cardiac Modality (ECG or PPG)", value=pol.require_cardiac_modality)
        with c2:
            min_comp = st.slider("Min Data Completeness", 0.1, 1.0, float(pol.min_completeness), 0.05)
            min_sqi = st.slider("Min Usable SQI Score", 0.1, 0.9, float(pol.min_quality_score), 0.05)
        with c3:
            conf_thr = st.slider("Confidence Threshold", 0.3, 0.95, float(pol.confidence_threshold), 0.05)
            ent_thr = st.slider("Max Normalised Entropy", 0.2, 1.0, float(pol.max_entropy_threshold), 0.05)

        st.session_state["reliability_policy"] = ReliabilityPolicy(
            min_usable_modalities=min_mods,
            require_cardiac_modality=req_cardiac,
            min_completeness=min_comp,
            min_quality_score=min_sqi,
            confidence_threshold=conf_thr,
            max_entropy_threshold=ent_thr,
        )

    ctx = get_active_window_context()
    if not ctx["windows"]:
        st.warning("No dataset loaded. Please place WESAD in `data/raw/WESAD/`.")
        return

    sqa = ctx["quality_reports"]
    rel = ctx["reliability"]
    sim_res = ctx["sim_result"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Reliability Decision</div>'
            f'<div style="margin-top:8px;">{reliability_badge_html(rel.outcome)}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        render_card(
            "Experimental Prediction Permitted",
            "YES" if rel.prediction_permitted else "NO — ABSTAIN",
            f"Usable modalities: {rel.usable_count}/3",
        )
    with c3:
        render_card(
            "Overall Data Completeness",
            f"{rel.completeness * 100:.1f}%",
            f"Mean SQI: {rel.mean_quality_score:.2f}",
        )

    st.subheader("Per-Modality Technical Breakdown")
    rows = []
    for mod in ("ecg", "ppg", "acc"):
        rep = sqa[mod]
        rows.append(
            {
                "Modality": mod.upper(),
                "Simulated Condition": sim_res.conditions[mod].value,
                "Quality Status": rep.status.value,
                "Heuristic SQI": round(rep.score, 3),
                "Missing (%)": round(rep.missing_ratio * 100.0, 1),
                "Diagnostic Reasons": "; ".join(rep.reasons),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if rel.warnings:
        st.subheader("System Warnings")
        for w in rel.warnings:
            st.warning(w)

    if rel.abstention_reasons:
        st.subheader("Reasons for Abstention")
        for r in rel.abstention_reasons:
            st.error(r)
    else:
        st.success("Evidence requirements satisfied for experimental analysis.")
