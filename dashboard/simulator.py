"""Page 3: Interactive Missing-Modality & Signal Degradation Simulator."""

from __future__ import annotations

import streamlit as st

from dashboard.state import get_active_window_context
from dashboard.theme import quality_badge_html, reliability_badge_html
from src.history_db import log_event
from src.missing_modality import (
    SCENARIO_PRESETS,
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
)


def render_simulator_page() -> None:
    st.title("Missing-Modality & Degradation Simulator")
    st.caption("Simulate sensor dropouts, partial missingness, flatlines, and signal corruption.")

    cfg: SimulationConfig = st.session_state["sim_config"]

    # Preset selector
    preset_choice = st.selectbox(
        "Quick Scenario Preset (Scenarios A–F)",
        ["Custom"] + list(SCENARIO_PRESETS.keys()),
    )
    if preset_choice != "Custom" and st.button("Apply Preset", type="primary"):
        st.session_state["sim_config"] = SimulationConfig.from_scenario(preset_choice, seed=cfg.seed)
        st.rerun()

    st.divider()
    deg_options = [d.value for d in DegradationType]

    cols = st.columns(3)
    updated_mods = {}
    for col, mod in zip(cols, ("ecg", "ppg", "acc")):
        mod_cfg: ModalitySimulationConfig = getattr(cfg, mod)
        with col:
            st.subheader(mod.upper())
            enabled = st.toggle(f"Enable {mod.upper()}", value=mod_cfg.enabled, key=f"sim_en_{mod}")
            deg_val = st.selectbox(
                "Degradation Mode",
                deg_options,
                index=deg_options.index(mod_cfg.degradation.value),
                key=f"sim_deg_{mod}",
                disabled=not enabled,
            )
            sev = st.slider(
                "Severity",
                min_value=0.0,
                max_value=1.0,
                value=float(mod_cfg.severity),
                step=0.05,
                key=f"sim_sev_{mod}",
                disabled=not enabled or deg_val == DegradationType.NONE.value,
            )
            updated_mods[mod] = ModalitySimulationConfig(
                enabled=enabled,
                degradation=DegradationType(deg_val),
                severity=sev,
            )

    seed = st.number_input("Simulation Random Seed", min_value=0, max_value=99999, value=int(cfg.seed))
    st.session_state["sim_config"] = SimulationConfig(
        ecg=updated_mods["ecg"],
        ppg=updated_mods["ppg"],
        acc=updated_mods["acc"],
        seed=int(seed),
    )

    st.divider()
    ctx = get_active_window_context()
    if ctx["windows"] is None or not ctx["windows"]:
        st.info("Load a dataset in `data/raw/` to observe live simulation effects on real signals.")
        return

    sim_res = ctx["sim_result"]
    sqa = ctx["quality_reports"]
    rel = ctx["reliability"]

    st.subheader("Resulting Signal Quality & System Reliability")
    r_cols = st.columns(3)
    for col, mod in zip(r_cols, ("ecg", "ppg", "acc")):
        rep = sqa[mod]
        cond = sim_res.conditions[mod]
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{mod.upper()}</div>
                    <div style="margin:6px 0;">{quality_badge_html(rep.status)} &nbsp; <strong>SQI: {rep.score:.2f}</strong></div>
                    <div class="metric-sub">
                        <strong>Condition:</strong> {cond.value}<br>
                        <strong>Missing:</strong> {rep.missing_ratio * 100:.1f}%<br>
                        <strong>Sim Note:</strong> {sim_res.applied_notes[mod]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"**Overall Reliability Outcome:** {reliability_badge_html(rel.outcome)}",
        unsafe_allow_html=True,
    )
    if rel.abstention_reasons:
        for reason in rel.abstention_reasons:
            st.warning(f"Abstention trigger: {reason}")

    if st.button("Log Simulation Snapshot to Experiment History"):
        log_event(
            event_type="simulation",
            dataset_source=ctx["recording"].source if ctx["recording"] else "",
            subject_id=ctx["genuine_window"].subject_id,
            missing_config={m: sim_res.conditions[m].value for m in ("ecg", "ppg", "acc")},
            quality_summary={m: {"status": sqa[m].status.value, "score": round(sqa[m].score, 3)} for m in ("ecg", "ppg", "acc")},
            model_used="SQA + Reliability Gate",
            outcome=rel.outcome.value,
            prediction="PERMITTED" if rel.prediction_permitted else "ABSTAINED",
        )
        st.success("Simulation snapshot saved to SQLite history.")
