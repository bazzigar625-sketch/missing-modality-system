"""Independent signal quality assessment (SQA) for ECG, PPG/BVP, and Accelerometer.

Each modality is evaluated independently using established signal-processing
heuristics (missing-sample ratio, flatline detection, spectral/derivative noise
proxies, saturation, discontinuities, and pulse regularity).

Note: Heuristic SQA flags technical signal integrity only and does NOT
establish clinical validity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from scipy.signal import welch

from src.preprocessing import SynchronisedWindow


class QualityStatus(str, Enum):
    GOOD = "GOOD"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class ModalityQualityReport:
    """Quality assessment output for a single modality window."""

    modality: str
    status: QualityStatus
    score: float  # Heuristic SQI in [0.0, 1.0]
    missing_ratio: float
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def _flatline_fraction(sig: np.ndarray, fs: float, tol: float = 1e-6) -> float:
    """Fraction of 1-second sub-windows whose standard deviation is <= tol."""
    win_len = max(4, int(round(fs)))
    if len(sig) < win_len:
        return 1.0 if np.std(sig) <= tol else 0.0
    n_blocks = len(sig) // win_len
    if n_blocks == 0:
        return 0.0
    blocks = sig[: n_blocks * win_len].reshape(n_blocks, win_len)
    stds = np.std(blocks, axis=1)
    return float(np.mean(stds <= tol))


def _discontinuity_ratio(sig: np.ndarray, z_thresh: float = 10.0) -> float:
    """Fraction of first-order differences exceeding ``z_thresh`` * MAD."""
    if len(sig) < 5:
        return 0.0
    diffs = np.abs(np.diff(sig))
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    scale = max(1.4826 * mad, 1e-8)
    return float(np.mean((diffs - med) / scale > z_thresh))


def _saturation_ratio(sig: np.ndarray, tol_frac: float = 1e-3) -> float:
    """Fraction of samples pinned at the exact min or max plateau."""
    ptp = float(np.ptp(sig))
    if ptp < 1e-12:
        return 1.0
    tol = tol_frac * ptp
    at_max = np.sum(sig >= np.max(sig) - tol)
    at_min = np.sum(sig <= np.min(sig) + tol)
    # Normal sine/cardiac peaks spend very little time at extremes (< 5%)
    return float((at_max + at_min) / len(sig))


def _band_power_ratio(sig: np.ndarray, fs: float, low: float, high: float) -> float:
    """Ratio of power in [low, high] Hz to total power using Welch's method."""
    if len(sig) < 16 or fs <= 0:
        return 0.0
    nperseg = min(len(sig), max(16, int(2 * fs)))
    freqs, psd = welch(sig, fs=fs, nperseg=nperseg)
    total_power = float(np.trapezoid(psd, freqs)) if hasattr(np, "trapezoid") else float(np.trapz(psd, freqs))
    if total_power <= 1e-12:
        return 0.0
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    band_power = float(np.trapezoid(psd[mask], freqs[mask])) if hasattr(np, "trapezoid") else float(np.trapz(psd[mask], freqs[mask]))
    return float(np.clip(band_power / total_power, 0.0, 1.0))


def assess_ecg_quality(ecg: Optional[np.ndarray], fs: float) -> ModalityQualityReport:
    """Assess technical signal quality of an ECG window."""
    if ecg is None or ecg.size == 0:
        return ModalityQualityReport(
            modality="ecg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=1.0,
            reasons=["ECG signal is absent."],
        )

    arr = np.asarray(ecg, dtype=np.float64).reshape(-1)
    valid_mask = np.isfinite(arr)
    missing_ratio = float(1.0 - np.mean(valid_mask))

    if missing_ratio >= 0.5 or np.sum(valid_mask) < max(10, int(fs)):
        return ModalityQualityReport(
            modality="ecg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=[f"Excessive missing/invalid ECG samples ({missing_ratio * 100:.1f}%)."],
        )

    valid = arr[valid_mask]
    std_val = float(np.std(valid))
    ptp_val = float(np.ptp(valid))
    flat_frac = _flatline_fraction(valid, fs)
    disc_ratio = _discontinuity_ratio(valid, z_thresh=12.0)
    # QRS + T-wave physiological band (0.5 - 40 Hz)
    phys_power = _band_power_ratio(valid - np.mean(valid), fs, 0.5, min(40.0, 0.45 * fs))
    # High-frequency noise proxy (> 45 Hz if fs allows)
    hf_noise = _band_power_ratio(valid - np.mean(valid), fs, 45.0, 0.49 * fs) if fs > 100.0 else 0.0

    reasons: List[str] = []
    score = 1.0

    if std_val < 1e-6 or flat_frac >= 0.70:
        return ModalityQualityReport(
            modality="ecg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=["ECG flatline / stuck sensor detected."],
            metrics={"std": std_val, "flatline_fraction": flat_frac},
        )

    if flat_frac > 0.20:
        reasons.append(f"Partial ECG flatline ({flat_frac * 100:.0f}% of sub-windows).")
        score -= 0.35

    if missing_ratio > 0.05:
        reasons.append(f"Partial missing ECG samples ({missing_ratio * 100:.1f}%).")
        score -= min(0.45, missing_ratio)

    if disc_ratio > 0.015:
        reasons.append(f"ECG signal discontinuities/spikes ({disc_ratio * 100:.1f}%).")
        score -= 0.30

    if hf_noise > 0.35 or phys_power < 0.35:
        reasons.append(f"Excessive ECG noise (in-band power={phys_power:.2f}, HF={hf_noise:.2f}).")
        score -= 0.35

    if ptp_val > 50.0:  # extreme amplitude outside typical mV range
        reasons.append(f"Abnormal ECG amplitude range (ptp={ptp_val:.2f}).")
        score -= 0.25

    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.30:
        status = QualityStatus.UNAVAILABLE
    elif reasons or score < 0.75:
        status = QualityStatus.DEGRADED
    else:
        status = QualityStatus.GOOD
        reasons.append("ECG passes technical quality checks.")

    return ModalityQualityReport(
        modality="ecg",
        status=status,
        score=score,
        missing_ratio=missing_ratio,
        reasons=reasons,
        metrics={
            "std": std_val,
            "ptp": ptp_val,
            "flatline_fraction": flat_frac,
            "discontinuity_ratio": disc_ratio,
            "in_band_power": phys_power,
            "hf_noise_ratio": hf_noise,
        },
    )


def assess_ppg_quality(ppg: Optional[np.ndarray], fs: float) -> ModalityQualityReport:
    """Assess technical signal quality of a PPG/BVP window."""
    if ppg is None or ppg.size == 0:
        return ModalityQualityReport(
            modality="ppg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=1.0,
            reasons=["PPG/BVP signal is absent."],
        )

    arr = np.asarray(ppg, dtype=np.float64).reshape(-1)
    valid_mask = np.isfinite(arr)
    missing_ratio = float(1.0 - np.mean(valid_mask))

    if missing_ratio >= 0.5 or np.sum(valid_mask) < max(10, int(fs)):
        return ModalityQualityReport(
            modality="ppg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=[f"Excessive missing/invalid PPG samples ({missing_ratio * 100:.1f}%)."],
        )

    valid = arr[valid_mask]
    std_val = float(np.std(valid))
    flat_frac = _flatline_fraction(valid, fs)
    sat_ratio = _saturation_ratio(valid)
    disc_ratio = _discontinuity_ratio(valid, z_thresh=10.0)
    cardiac_power = _band_power_ratio(valid - np.mean(valid), fs, 0.5, min(5.0, 0.45 * fs))

    # Autocorrelation periodicity check in plausible HR lag [0.35s, 1.8s]
    centered = valid - np.mean(valid)
    ac_peak = 0.0
    if std_val > 1e-8 and len(centered) > int(1.8 * fs):
        ac = np.correlate(centered, centered, mode="full")
        ac = ac[len(centered) - 1 :]
        if ac[0] > 0:
            ac = ac / ac[0]
            lag_min = max(1, int(0.35 * fs))
            lag_max = min(len(ac) - 1, int(1.8 * fs))
            if lag_max > lag_min:
                ac_peak = float(np.max(ac[lag_min:lag_max]))

    reasons: List[str] = []
    score = 1.0

    if std_val < 1e-6 or flat_frac >= 0.70:
        return ModalityQualityReport(
            modality="ppg",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=["PPG flatline / stuck sensor detected."],
            metrics={"std": std_val, "flatline_fraction": flat_frac},
        )

    if flat_frac > 0.20:
        reasons.append(f"Partial PPG flatline ({flat_frac * 100:.0f}% of sub-windows).")
        score -= 0.35

    if missing_ratio > 0.05:
        reasons.append(f"Partial missing PPG samples ({missing_ratio * 100:.1f}%).")
        score -= min(0.45, missing_ratio)

    if sat_ratio > 0.15:
        reasons.append(f"PPG signal saturation detected ({sat_ratio * 100:.1f}% at extremes).")
        score -= 0.30

    if disc_ratio > 0.02:
        reasons.append(f"PPG discontinuities/spikes ({disc_ratio * 100:.1f}%).")
        score -= 0.25

    if cardiac_power < 0.35:
        reasons.append(f"Low cardiac-band power ({cardiac_power:.2f}); excessive noise/motion artifact.")
        score -= 0.30

    if ac_peak < 0.15 and len(centered) > int(1.8 * fs):
        reasons.append(f"Irregular PPG pulse periodicity (autocorr peak={ac_peak:.2f}).")
        score -= 0.20

    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.30:
        status = QualityStatus.UNAVAILABLE
    elif reasons or score < 0.75:
        status = QualityStatus.DEGRADED
    else:
        status = QualityStatus.GOOD
        reasons.append("PPG passes technical quality checks.")

    return ModalityQualityReport(
        modality="ppg",
        status=status,
        score=score,
        missing_ratio=missing_ratio,
        reasons=reasons,
        metrics={
            "std": std_val,
            "flatline_fraction": flat_frac,
            "saturation_ratio": sat_ratio,
            "discontinuity_ratio": disc_ratio,
            "cardiac_band_power": cardiac_power,
            "autocorr_peak": ac_peak,
        },
    )


def assess_acc_quality(acc: Optional[np.ndarray], fs: float) -> ModalityQualityReport:
    """Assess technical signal quality of a 3-axis Accelerometer window."""
    if acc is None or acc.size == 0:
        return ModalityQualityReport(
            modality="acc",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=1.0,
            reasons=["Accelerometer signal is absent."],
        )

    arr = np.asarray(acc, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return ModalityQualityReport(
            modality="acc",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=1.0,
            reasons=[f"Invalid ACC shape {arr.shape}; expected (N, 3)."],
        )

    valid_mask = np.all(np.isfinite(arr), axis=1)
    missing_ratio = float(1.0 - np.mean(valid_mask))

    if missing_ratio >= 0.5 or np.sum(valid_mask) < max(5, int(fs)):
        return ModalityQualityReport(
            modality="acc",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=[f"Excessive missing/invalid ACC frames ({missing_ratio * 100:.1f}%)."],
        )

    valid = arr[valid_mask]
    axis_stds = np.std(valid, axis=0)
    mean_std = float(np.mean(axis_stds))
    mag = np.sqrt(np.sum(valid ** 2, axis=1))
    flat_frac = _flatline_fraction(mag, fs, tol=1e-5)
    disc_ratio = _discontinuity_ratio(mag, z_thresh=12.0)

    reasons: List[str] = []
    score = 1.0

    # Complete constant reading across all 3 axes (e.g. stuck/disconnected)
    if np.all(axis_stds < 1e-6) or flat_frac >= 0.85:
        return ModalityQualityReport(
            modality="acc",
            status=QualityStatus.UNAVAILABLE,
            score=0.0,
            missing_ratio=missing_ratio,
            reasons=["Accelerometer constant readings / sensor stuck."],
            metrics={"mean_axis_std": mean_std, "flatline_fraction": flat_frac},
        )

    if flat_frac > 0.25:
        reasons.append(f"Partial ACC flatline ({flat_frac * 100:.0f}% of sub-windows).")
        score -= 0.35

    if missing_ratio > 0.05:
        reasons.append(f"Partial missing ACC frames ({missing_ratio * 100:.1f}%).")
        score -= min(0.45, missing_ratio)

    if disc_ratio > 0.02:
        reasons.append(f"Unexpected ACC discontinuities ({disc_ratio * 100:.1f}%).")
        score -= 0.30

    if np.max(mag) > 500.0:  # extreme saturation/spike
        reasons.append(f"Abnormal ACC magnitude spike (max={np.max(mag):.1f}).")
        score -= 0.30

    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.30:
        status = QualityStatus.UNAVAILABLE
    elif reasons or score < 0.75:
        status = QualityStatus.DEGRADED
    else:
        status = QualityStatus.GOOD
        reasons.append("Accelerometer passes technical quality checks.")

    return ModalityQualityReport(
        modality="acc",
        status=status,
        score=score,
        missing_ratio=missing_ratio,
        reasons=reasons,
        metrics={
            "mean_axis_std": mean_std,
            "flatline_fraction": flat_frac,
            "discontinuity_ratio": disc_ratio,
            "max_magnitude": float(np.max(mag)),
        },
    )


def assess_window_quality(window: SynchronisedWindow) -> Dict[str, ModalityQualityReport]:
    """Assess signal quality independently for ECG, PPG, and ACC in a window."""
    return {
        "ecg": assess_ecg_quality(window.ecg, window.fs.get("ecg", 0.0)),
        "ppg": assess_ppg_quality(window.ppg, window.fs.get("ppg", 0.0)),
        "acc": assess_acc_quality(window.acc, window.fs.get("acc", 0.0)),
    }
