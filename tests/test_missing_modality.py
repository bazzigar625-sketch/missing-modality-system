"""Unit tests for the missing-modality and degradation simulation engine."""

import numpy as np

from src.missing_modality import (
    SCENARIO_PRESETS,
    DegradationType,
    ModalityCondition,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.preprocessing import SynchronisedWindow


def _make_window() -> SynchronisedWindow:
    t_ecg = np.arange(7000) / 700.0
    t_ppg = np.arange(640) / 64.0
    t_acc = np.arange(320) / 32.0
    return SynchronisedWindow(
        subject_id="S2",
        window_idx=0,
        start_sec=0.0,
        end_sec=10.0,
        ecg=np.sin(2 * np.pi * 1.2 * t_ecg),
        ppg=np.sin(2 * np.pi * 1.2 * t_ppg),
        acc=np.column_stack([
            0.2 * np.sin(t_acc),
            0.2 * np.cos(t_acc),
            np.ones_like(t_acc) + 0.05 * np.sin(2 * t_acc),
        ]),
        fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0, "label": 700.0},
        label=1,
        label_purity=1.0,
    )


def test_all_scenario_presets():
    win = _make_window()
    for name in SCENARIO_PRESETS:
        cfg = SimulationConfig.from_scenario(name, seed=42)
        res = simulate_missing_and_degradation(win, cfg)
        for mod in ("ecg", "ppg", "acc"):
            enabled = SCENARIO_PRESETS[name][mod]
            if enabled:
                assert getattr(res.window, mod) is not None
                assert res.conditions[mod] == ModalityCondition.PRESENT_USABLE
            else:
                assert getattr(res.window, mod) is None
                assert res.conditions[mod] == ModalityCondition.ENTIRELY_MISSING


def test_degradation_modes_and_immutability():
    win = _make_window()
    ecg_orig = win.ecg.copy()

    for deg, expected_cond in [
        (DegradationType.GAUSSIAN_NOISE, ModalityCondition.PRESENT_CORRUPTED),
        (DegradationType.AMPLITUDE_REDUCTION, ModalityCondition.PRESENT_CORRUPTED),
        (DegradationType.SIGNAL_DROPOUT, ModalityCondition.PARTIALLY_MISSING),
        (DegradationType.FLATLINE, ModalityCondition.PRESENT_CORRUPTED),
        (DegradationType.RANDOM_MISSING_SEGMENTS, ModalityCondition.PARTIALLY_MISSING),
        (DegradationType.INVALID_CORRUPTED, ModalityCondition.PRESENT_CORRUPTED),
    ]:
        cfg = SimulationConfig(
            ecg=ModalitySimulationConfig(enabled=True, degradation=deg, severity=0.8),
            seed=123,
        )
        res = simulate_missing_and_degradation(win, cfg)
        assert res.conditions["ecg"] == expected_cond
        # Original window must remain untouched
        assert np.array_equal(win.ecg, ecg_orig)
        if expected_cond == ModalityCondition.PARTIALLY_MISSING:
            assert np.any(np.isnan(res.window.ecg))
