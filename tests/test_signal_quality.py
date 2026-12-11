"""Unit tests for independent per-modality Signal Quality Assessment (SQA)."""

import numpy as np

from src.signal_quality import (
    QualityStatus,
    assess_acc_quality,
    assess_ecg_quality,
    assess_ppg_quality,
)


def test_clean_signals_are_good():
    t_ecg = np.arange(7000) / 700.0
    ecg = np.sin(2 * np.pi * 1.2 * t_ecg) + 0.4 * np.sin(2 * np.pi * 8.0 * t_ecg)
    rep_ecg = assess_ecg_quality(ecg, 700.0)
    assert rep_ecg.status == QualityStatus.GOOD

    t_ppg = np.arange(640) / 64.0
    ppg = np.sin(2 * np.pi * 1.2 * t_ppg)
    rep_ppg = assess_ppg_quality(ppg, 64.0)
    assert rep_ppg.status == QualityStatus.GOOD

    t_acc = np.arange(320) / 32.0
    acc = np.column_stack([
        0.2 * np.sin(2 * np.pi * 0.8 * t_acc),
        0.2 * np.cos(2 * np.pi * 0.8 * t_acc),
        1.0 + 0.1 * np.sin(2 * np.pi * 1.5 * t_acc),
    ])
    rep_acc = assess_acc_quality(acc, 32.0)
    assert rep_acc.status == QualityStatus.GOOD


def test_flatline_and_missing_are_unavailable():
    assert assess_ecg_quality(None, 700.0).status == QualityStatus.UNAVAILABLE
    assert assess_ppg_quality(np.ones(640), 64.0).status == QualityStatus.UNAVAILABLE
    assert assess_acc_quality(np.zeros((320, 3)), 32.0).status == QualityStatus.UNAVAILABLE


def test_noisy_and_partial_missing_are_degraded_or_unavailable():
    rng = np.random.default_rng(7)
    # High-frequency white noise at 700 Hz -> > 45 Hz power dominates
    noisy_ecg = rng.normal(0.0, 5.0, size=7000)
    rep = assess_ecg_quality(noisy_ecg, 700.0)
    assert rep.status in (QualityStatus.DEGRADED, QualityStatus.UNAVAILABLE)

    # 30% missing PPG
    t_ppg = np.arange(640) / 64.0
    ppg = np.sin(2 * np.pi * 1.2 * t_ppg)
    ppg[:192] = np.nan
    rep_p = assess_ppg_quality(ppg, 64.0)
    assert rep_p.status == QualityStatus.DEGRADED
    assert rep_p.missing_ratio > 0.25
