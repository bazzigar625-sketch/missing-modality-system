"""Shared styling, status badges, and session helpers for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from src.reliability import ReliabilityOutcome
from src.signal_quality import QualityStatus


CUSTOM_CSS = """
<style>
    /* Dark navy / charcoal biomedical research theme */
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    .metric-card {
        background: linear-gradient(145deg, #111827, #162032);
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .metric-sub {
        font-size: 0.80rem;
        color: #64748b;
        margin-top: 4px;
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-good {
        background-color: rgba(20, 184, 166, 0.16);
        color: #2dd4bf;
        border: 1px solid rgba(45, 212, 191, 0.35);
    }
    .badge-degraded {
        background-color: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .badge-unavailable {
        background-color: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.35);
    }
    .badge-info {
        background-color: rgba(56, 189, 248, 0.16);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .disclaimer-bar {
        background-color: #111827;
        border-left: 3px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-bottom: 16px;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def quality_badge_html(status: QualityStatus) -> str:
    if status == QualityStatus.GOOD:
        return '<span class="badge badge-good">GOOD</span>'
    if status == QualityStatus.DEGRADED:
        return '<span class="badge badge-degraded">DEGRADED</span>'
    return '<span class="badge badge-unavailable">UNAVAILABLE</span>'


def reliability_badge_html(outcome: ReliabilityOutcome) -> str:
    if outcome == ReliabilityOutcome.RELIABLE_ANALYSIS:
        return '<span class="badge badge-good">RELIABLE ANALYSIS</span>'
    if outcome == ReliabilityOutcome.DEGRADED_ANALYSIS:
        return '<span class="badge badge-degraded">DEGRADED ANALYSIS</span>'
    if outcome == ReliabilityOutcome.INSUFFICIENT_INFORMATION:
        return '<span class="badge badge-info">INSUFFICIENT INFORMATION (ABSTAIN)</span>'
    return '<span class="badge badge-unavailable">SYSTEM UNAVAILABLE</span>'


def render_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_dark_layout(fig, title: str = "", height: int = 280):
    fig.update_layout(
        title=title,
        height=height,
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b1120",
        margin=dict(l=40, r=20, t=38, b=32),
        font=dict(color="#cbd5e1", size=12),
    )
    return fig
