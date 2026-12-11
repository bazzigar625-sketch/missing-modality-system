"""Page 5: Subject-Independent Machine Learning Experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import plotly_dark_layout
from src.data_loader import discover_wesad_subjects, load_wesad_subject
from src.evaluation import EVAL_SCENARIOS, run_subject_independent_benchmark
from src.feature_extraction import ALL_FEATURE_NAMES, extract_feature_vector
from src.history_db import log_event
from src.model import CrossModalFeatureReconstructor
from src.preprocessing import segment_multimodal_recording


RESULTS_JSON = Path("experiments/results/benchmark_results.json")


def _load_saved_results():
    if st.session_state.get("benchmark_results") is not None:
        return st.session_state["benchmark_results"]
    if RESULTS_JSON.is_file():
        with RESULTS_JSON.open("r", encoding="utf-8") as f:
            data = json.load(f)
        st.session_state["benchmark_results"] = data
        return data
    return None


def render_experiments_page() -> None:
    st.title("Model Experiments — Missing-Modality Resilience")
    st.caption(
        "Subject-independent evaluation (Leave-One-Subject-Out / GroupKFold). "
        "Stress/affect labels are used strictly for experimental benchmarking, not clinical diagnosis."
    )

    subjects = discover_wesad_subjects("data/raw/WESAD")
    if len(subjects) < 2:
        st.warning(
            f"Found {len(subjects)} WESAD subject(s) in `data/raw/WESAD/`. "
            "At least 2 subjects are required for subject-independent validation."
        )
    else:
        with st.expander("Run Subject-Independent Benchmark", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                backbone = st.selectbox("Classifier Backbone", ["random_forest", "logistic_regression"])
            with c2:
                cv_mode = st.selectbox("Validation Protocol", ["loso", "group_kfold"])
            with c3:
                max_dur = st.number_input("Max Seconds / Subject", min_value=120, max_value=3600, value=600, step=120)
            with c4:
                win_sec = st.number_input("Window Duration (s)", min_value=5.0, max_value=30.0, value=10.0, step=5.0)

            sel_subjects = st.multiselect("Subjects to Include", subjects, default=subjects)

            if st.button("Execute Subject-Independent Experiment", type="primary"):
                if len(sel_subjects) < 2:
                    st.error("Select at least 2 subjects.")
                else:
                    with st.spinner("Extracting features and running subject-independent CV..."):
                        X_rows, y_rows, g_rows = [], [], []
                        for sid in sel_subjects:
                            rec = load_wesad_subject(Path("data/raw/WESAD") / sid, max_duration_sec=float(max_dur))
                            wins = segment_multimodal_recording(rec, window_sec=float(win_sec), overlap=0.5, valid_labels=(1, 2, 3))
                            for w in wins:
                                if w.label is not None:
                                    X_rows.append(extract_feature_vector(w, ALL_FEATURE_NAMES))
                                    y_rows.append(int(w.label))
                                    g_rows.append(sid)

                        X = np.vstack(X_rows)
                        y = np.array(y_rows, dtype=np.int64)
                        groups = np.array(g_rows)

                        bench = run_subject_independent_benchmark(
                            X, y, groups, backbone=backbone, cv_mode=cv_mode
                        )
                        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
                        with RESULTS_JSON.open("w", encoding="utf-8") as f:
                            json.dump(bench, f, indent=2)
                        st.session_state["benchmark_results"] = bench

                        complete_f1 = bench["results"]["CompleteBaseline"]["Complete (ECG+PPG+ACC)"]["macro_f1"]
                        log_event(
                            event_type="ml_benchmark",
                            dataset_source="WESAD",
                            subject_id=f"{len(sel_subjects)} subjects",
                            missing_config={"scenarios": list(EVAL_SCENARIOS.keys())},
                            model_used=f"{backbone} ({cv_mode})",
                            outcome="COMPLETED",
                            prediction=f"Complete Macro-F1={complete_f1:.3f}",
                            metrics={"n_samples": bench["n_samples"], "n_subjects": bench["n_subjects"]},
                        )
                    st.success("Experiment completed and saved.")

    bench = _load_saved_results()
    if bench is None:
        st.info("No saved benchmark results found yet. Run an experiment above once WESAD is available.")
        return

    st.subheader(
        f"Benchmark Results ({bench['backbone']} | {bench['cv_mode'].upper()} | "
        f"{bench['n_subjects']} subjects, {bench['n_samples']} windows)"
    )

    rows = []
    for model_name, scen_dict in bench["results"].items():
        for scen_name, m in scen_dict.items():
            rows.append(
                {
                    "Model": model_name,
                    "Scenario": scen_name,
                    "Accuracy": round(m["accuracy"], 4),
                    "Balanced Acc": round(m["balanced_accuracy"], 4),
                    "Macro F1": round(m["macro_f1"], 4),
                    "Precision": round(m["precision_macro"], 4),
                    "Recall": round(m["recall_macro"], 4),
                    "AUROC": round(m["auroc"], 4) if m["auroc"] is not None else None,
                }
            )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    fig = px.bar(
        df,
        x="Scenario",
        y="Macro F1",
        color="Model",
        barmode="group",
        color_discrete_sequence=["#38bdf8", "#14b8a6", "#a78bfa"],
    )
    st.plotly_chart(plotly_dark_layout(fig, title="Macro F1-Score Across Missing-Modality Scenarios", height=360), use_container_width=True)

    # Confusion Matrix viewer
    c1, c2 = st.columns(2)
    with c1:
        cm_model = st.selectbox("Confusion Matrix Model", list(bench["results"].keys()))
    with c2:
        cm_scen = st.selectbox("Confusion Matrix Scenario", list(EVAL_SCENARIOS.keys()))

    cm = np.array(bench["results"][cm_model][cm_scen]["confusion_matrix"])
    lbls = [str(c) for c in bench["results"][cm_model][cm_scen]["labels"]]
    fig_cm = go.Figure(
        data=go.Heatmap(z=cm, x=lbls, y=lbls, colorscale="Teal", text=cm, texttemplate="%{text}")
    )
    fig_cm.update_xaxes(title_text="Predicted Label")
    fig_cm.update_yaxes(title_text="True Label")
    st.plotly_chart(plotly_dark_layout(fig_cm, title=f"Confusion Matrix — {cm_model} ({cm_scen})", height=320), use_container_width=True)
