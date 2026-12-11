"""Configurable missing-modality and sensor degradation simulation engine.

Supports Scenarios A-F (complete, single missing, multiple missing, complete failure)
and 6 degradation types with configurable severity. Original windows are never
mutated in place, and missing segments are represented as ``None`` or ``np.nan``
(never silently replaced with zeros).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from src.preprocessing import SynchronisedWindow


MODALITIES = ("ecg", "ppg", "acc")


class ModalityCondition(str, Enum):
    """Explicit 4-level condition distinguishing absence from partial loss/corruption."""

    ENTIRELY_MISSING = "ENTIRELY_MISSING"
    PARTIALLY_MISSING = "PARTIALLY_MISSING"
    PRESENT_CORRUPTED = "PRESENT_CORRUPTED"
    PRESENT_USABLE = "PRESENT_USABLE"


class DegradationType(str, Enum):
    NONE = "none"
    GAUSSIAN_NOISE = "gaussian_noise"
    AMPLITUDE_REDUCTION = "amplitude_reduction"
    SIGNAL_DROPOUT = "signal_dropout"
    FLATLINE = "flatline"
    RANDOM_MISSING_SEGMENTS = "random_missing_segments"
    INVALID_CORRUPTED = "invalid_corrupted"


SCENARIO_PRESETS: Dict[str, Dict[str, bool]] = {
    "Scenario A: Complete Data": {"ecg": True, "ppg": True, "acc": True},
    "Scenario B: Missing ECG": {"ecg": False, "ppg": True, "acc": True},
    "Scenario C: Missing PPG": {"ecg": True, "ppg": False, "acc": True},
    "Scenario D: Missing Accelerometer": {"ecg": True, "ppg": True, "acc": False},
    "Scenario E1: ECG Only (Multiple Missing)": {"ecg": True, "ppg": False, "acc": False},
    "Scenario E2: PPG Only (Multiple Missing)": {"ecg": False, "ppg": True, "acc": False},
    "Scenario E3: ACC Only (Multiple Missing)": {"ecg": False, "ppg": False, "acc": True},
    "Scenario F: Complete Sensor Failure": {"ecg": False, "ppg": False, "acc": False},
}


@dataclass
class ModalitySimulationConfig:
    """Configuration for a single modality's availability and degradation."""

    enabled: bool = True
    degradation: DegradationType = DegradationType.NONE
    severity: float = 0.5  # [0.0, 1.0]


@dataclass
class SimulationConfig:
    """Full multimodal simulation configuration."""

    ecg: ModalitySimulationConfig = field(default_factory=ModalitySimulationConfig)
    ppg: ModalitySimulationConfig = field(default_factory=ModalitySimulationConfig)
    acc: ModalitySimulationConfig = field(default_factory=ModalitySimulationConfig)
    seed: int = 42

    @classmethod
    def from_scenario(cls, scenario_name: str, seed: int = 42) -> "SimulationConfig":
        preset = SCENARIO_PRESETS[scenario_name]
        return cls(
            ecg=ModalitySimulationConfig(enabled=preset["ecg"]),
            ppg=ModalitySimulationConfig(enabled=preset["ppg"]),
            acc=ModalitySimulationConfig(enabled=preset["acc"]),
            seed=seed,
        )


@dataclass
class SimulatedWindowResult:
    """Output of applying missing-modality and degradation simulation."""

    window: SynchronisedWindow
    conditions: Dict[str, ModalityCondition]
    applied_notes: Dict[str, str]


def _apply_degradation_to_array(
    arr: np.ndarray,
    degradation: DegradationType,
    severity: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, ModalityCondition, str]:
    """Apply a degradation mode to a 1D or 2D (N, 3) array without mutating input."""
    sev = float(np.clip(severity, 0.0, 1.0))
    out = np.array(arr, dtype=np.float64, copy=True)

    if degradation == DegradationType.NONE or sev == 0.0:
        return out, ModalityCondition.PRESENT_USABLE, "No simulated degradation."

    n = out.shape[0]
    sig_std = float(np.nanstd(out))
    scale = sig_std if sig_std > 1e-8 else 1.0

    if degradation == DegradationType.GAUSSIAN_NOISE:
        noise_std = (0.2 + 2.8 * sev) * scale
        out = out + rng.normal(0.0, noise_std, size=out.shape)
        return (
            out,
            ModalityCondition.PRESENT_CORRUPTED,
            f"Gaussian noise injected (std={noise_std:.3f}, severity={sev:.2f}).",
        )

    if degradation == DegradationType.AMPLITUDE_REDUCTION:
        # severity=1.0 -> 2% of original amplitude; severity=0.5 -> 25%
        factor = max(0.02, 1.0 - 0.98 * sev)
        out = out * factor
        return (
            out,
            ModalityCondition.PRESENT_CORRUPTED,
            f"Amplitude reduced to {factor * 100:.1f}% of original.",
        )

    if degradation == DegradationType.SIGNAL_DROPOUT:
        drop_len = max(1, int(round((0.15 + 0.70 * sev) * n)))
        start = int(rng.integers(0, max(1, n - drop_len + 1)))
        out[start : start + drop_len] = np.nan
        return (
            out,
            ModalityCondition.PARTIALLY_MISSING,
            f"Contiguous dropout of {drop_len}/{n} samples ({drop_len / n * 100:.1f}%).",
        )

    if degradation == DegradationType.FLATLINE:
        # Replace either the whole window (sev >= 0.7) or a contiguous segment with constant
        if sev >= 0.7:
            const_val = float(np.nanmedian(out)) if np.any(np.isfinite(out)) else 0.0
            out[:] = const_val
            return (
                out,
                ModalityCondition.PRESENT_CORRUPTED,
                f"Full flatline / stuck sensor at {const_val:.3f}.",
            )
        seg_len = max(2, int(round((0.3 + 0.6 * sev) * n)))
        start = int(rng.integers(0, max(1, n - seg_len + 1)))
        const_val = float(out[start]) if np.isfinite(out[start]) else 0.0
        out[start : start + seg_len] = const_val
        return (
            out,
            ModalityCondition.PRESENT_CORRUPTED,
            f"Partial flatline over {seg_len}/{n} samples ({seg_len / n * 100:.1f}%).",
        )

    if degradation == DegradationType.RANDOM_MISSING_SEGMENTS:
        total_missing = max(1, int(round((0.10 + 0.65 * sev) * n)))
        n_chunks = int(rng.integers(2, 6))
        chunk_size = max(1, total_missing // n_chunks)
        for _ in range(n_chunks):
            s = int(rng.integers(0, max(1, n - chunk_size + 1)))
            out[s : s + chunk_size] = np.nan
        frac = float(np.mean(~np.isfinite(out)))
        return (
            out,
            ModalityCondition.PARTIALLY_MISSING,
            f"Random missing segments ({frac * 100:.1f}% samples NaN).",
        )

    if degradation == DegradationType.INVALID_CORRUPTED:
        # Mix of extreme spikes and NaN/Inf corruptions
        n_corrupt = max(1, int(round((0.05 + 0.45 * sev) * n)))
        idx = rng.choice(n, size=n_corrupt, replace=False)
        half = n_corrupt // 2
        if half > 0:
            out[idx[:half]] = np.nan
        spike_idx = idx[half:]
        if len(spike_idx) > 0:
            signs = rng.choice([-1.0, 1.0], size=out[spike_idx].shape)
            out[spike_idx] = signs * (15.0 + 35.0 * sev) * scale
        return (
            out,
            ModalityCondition.PRESENT_CORRUPTED,
            f"Corrupted readings ({n_corrupt}/{n} samples with NaN/spikes).",
        )

    return out, ModalityCondition.PRESENT_USABLE, "Unknown degradation ignored."


def simulate_missing_and_degradation(
    window: SynchronisedWindow,
    config: SimulationConfig,
) -> SimulatedWindowResult:
    """Apply missing-modality and degradation settings to a ``SynchronisedWindow``."""
    rng = np.random.default_rng(config.seed + window.window_idx)
    sim_win = deepcopy(window)
    conditions: Dict[str, ModalityCondition] = {}
    notes: Dict[str, str] = {}

    mod_configs = {"ecg": config.ecg, "ppg": config.ppg, "acc": config.acc}

    for mod in MODALITIES:
        cfg = mod_configs[mod]
        signal = getattr(sim_win, mod)

        if not cfg.enabled or signal is None:
            setattr(sim_win, mod, None)
            sim_win.provenance[mod] = "missing"
            conditions[mod] = ModalityCondition.ENTIRELY_MISSING
            notes[mod] = "Modality disabled / sensor disconnected." if not cfg.enabled else "Modality absent in source data."
            continue

        degraded, cond, note = _apply_degradation_to_array(
            signal, cfg.degradation, cfg.severity, rng
        )
        setattr(sim_win, mod, degraded)
        conditions[mod] = cond
        notes[mod] = note
        sim_win.provenance[mod] = "genuine" if cond == ModalityCondition.PRESENT_USABLE else "corrupted"

    return SimulatedWindowResult(
        window=sim_win,
        conditions=conditions,
        applied_notes=notes,
    )
