"""Independent per-modality feature extraction for ECG, PPG/BVP, and Accelerometer.

Missing or unusable modalities yield ``np.nan`` feature vectors rather than zeros
so downstream missing-modality handlers never confuse absent data with zero readings.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

from src.preprocessing import (
    SynchronisedWindow,
    compute_acc_magnitude,
    preprocess_acc,
    preprocess_ecg,
    preprocess_ppg,
)


ECG_FEATURE_NAMES: List[str] = [
    "ecg_mean",
    "ecg_std",
    "ecg_rms",
    "ecg_ptp",
    "ecg_skew",
    "ecg_kurtosis",
    "ecg_hr_bpm",
    "ecg_rr_mean_ms",
    "ecg_sdnn_ms",
    "ecg_rmssd_ms",
]

PPG_FEATURE_NAMES: List[str] = [
    "ppg_mean",
    "ppg_std",
    "ppg_ptp",
    "ppg_skew",
    "ppg_kurtosis",
    "ppg_pr_bpm",
    "ppg_ibi_mean_ms",
    "ppg_ibi_std_ms",
    "ppg_pulse_amp_mean",
]

ACC_FEATURE_NAMES: List[str] = [
    "acc_x_mean",
    "acc_y_mean",
    "acc_z_mean",
    "acc_x_std",
    "acc_y_std",
    "acc_z_std",
    "acc_mag_mean",
    "acc_mag_std",
    "acc_mag_ptp",
    "acc_mag_energy",
    "acc_sma",
    "acc_jerk_rms",
]

ALL_FEATURE_NAMES: List[str] = ECG_FEATURE_NAMES + PPG_FEATURE_NAMES + ACC_FEATURE_NAMES


def _nan_dict(names: List[str]) -> Dict[str, float]:
    return {name: float("nan") for name in names}


def _safe_skew(x: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12:
        return 0.0
    val = float(skew(x, bias=False))
    return val if np.isfinite(val) else 0.0


def _safe_kurtosis(x: np.ndarray) -> float:
    if len(x) < 4 or np.std(x) < 1e-12:
        return 0.0
    val = float(kurtosis(x, bias=False))
    return val if np.isfinite(val) else 0.0


def extract_ecg_features(ecg: Optional[np.ndarray], fs: float) -> Dict[str, float]:
    """Extract time-domain and HRV features from an ECG window."""
    if ecg is None or len(ecg) == 0 or fs <= 0:
        return _nan_dict(ECG_FEATURE_NAMES)

    prep = preprocess_ecg(ecg, fs=fs)
    if not prep.is_usable or prep.filtered is None:
        return _nan_dict(ECG_FEATURE_NAMES)

    sig = prep.filtered[prep.valid_mask] if np.any(prep.valid_mask) else prep.filtered
    if sig.size < 10:
        return _nan_dict(ECG_FEATURE_NAMES)

    std_val = float(np.std(sig))
    feats: Dict[str, float] = {
        "ecg_mean": float(np.mean(sig)),
        "ecg_std": std_val,
        "ecg_rms": float(np.sqrt(np.mean(sig ** 2))),
        "ecg_ptp": float(np.ptp(sig)),
        "ecg_skew": _safe_skew(sig),
        "ecg_kurtosis": _safe_kurtosis(sig),
        "ecg_hr_bpm": float("nan"),
        "ecg_rr_mean_ms": float("nan"),
        "ecg_sdnn_ms": float("nan"),
        "ecg_rmssd_ms": float("nan"),
    }

    if std_val > 1e-8:
        min_dist = max(1, int(0.30 * fs))  # >= 300 ms refractory period (<= 200 BPM)
        peaks, _ = find_peaks(prep.filtered, distance=min_dist, prominence=0.5 * std_val)
        if len(peaks) >= 2:
            rr_sec = np.diff(peaks) / fs
            # Filter physiologically plausible RR intervals (0.3s to 2.0s -> 30 to 200 BPM)
            plausible = rr_sec[(rr_sec >= 0.30) & (rr_sec <= 2.0)]
            if len(plausible) >= 1:
                rr_ms = plausible * 1000.0
                mean_rr = float(np.mean(rr_ms))
                feats["ecg_rr_mean_ms"] = mean_rr
                feats["ecg_hr_bpm"] = float(60000.0 / mean_rr) if mean_rr > 0 else float("nan")
                feats["ecg_sdnn_ms"] = float(np.std(rr_ms)) if len(rr_ms) >= 2 else 0.0
                if len(rr_ms) >= 2:
                    diffs = np.diff(rr_ms)
                    feats["ecg_rmssd_ms"] = float(np.sqrt(np.mean(diffs ** 2)))
                else:
                    feats["ecg_rmssd_ms"] = 0.0

    return feats


def extract_ppg_features(ppg: Optional[np.ndarray], fs: float) -> Dict[str, float]:
    """Extract time-domain and pulse-rate features from a PPG/BVP window."""
    if ppg is None or len(ppg) == 0 or fs <= 0:
        return _nan_dict(PPG_FEATURE_NAMES)

    prep = preprocess_ppg(ppg, fs=fs)
    if not prep.is_usable or prep.filtered is None:
        return _nan_dict(PPG_FEATURE_NAMES)

    sig = prep.filtered[prep.valid_mask] if np.any(prep.valid_mask) else prep.filtered
    if sig.size < 10:
        return _nan_dict(PPG_FEATURE_NAMES)

    std_val = float(np.std(sig))
    feats: Dict[str, float] = {
        "ppg_mean": float(np.mean(sig)),
        "ppg_std": std_val,
        "ppg_ptp": float(np.ptp(sig)),
        "ppg_skew": _safe_skew(sig),
        "ppg_kurtosis": _safe_kurtosis(sig),
        "ppg_pr_bpm": float("nan"),
        "ppg_ibi_mean_ms": float("nan"),
        "ppg_ibi_std_ms": float("nan"),
        "ppg_pulse_amp_mean": float("nan"),
    }

    if std_val > 1e-8:
        min_dist = max(1, int(0.32 * fs))
        peaks, props = find_peaks(prep.filtered, distance=min_dist, prominence=0.35 * std_val)
        if len(peaks) >= 2:
            ibi_sec = np.diff(peaks) / fs
            plausible = ibi_sec[(ibi_sec >= 0.30) & (ibi_sec <= 2.0)]
            if len(plausible) >= 1:
                ibi_ms = plausible * 1000.0
                mean_ibi = float(np.mean(ibi_ms))
                feats["ppg_ibi_mean_ms"] = mean_ibi
                feats["ppg_pr_bpm"] = float(60000.0 / mean_ibi) if mean_ibi > 0 else float("nan")
                feats["ppg_ibi_std_ms"] = float(np.std(ibi_ms)) if len(ibi_ms) >= 2 else 0.0
            if "prominences" in props and len(props["prominences"]) > 0:
                feats["ppg_pulse_amp_mean"] = float(np.mean(props["prominences"]))

    return feats


def extract_acc_features(acc: Optional[np.ndarray], fs: float) -> Dict[str, float]:
    """Extract 3-axis and magnitude movement features from an Accelerometer window."""
    if acc is None or len(acc) == 0 or fs <= 0:
        return _nan_dict(ACC_FEATURE_NAMES)

    prep = preprocess_acc(acc, fs=fs)
    if not prep.is_usable or prep.filtered is None:
        return _nan_dict(ACC_FEATURE_NAMES)

    sig = prep.filtered[prep.valid_mask] if np.any(prep.valid_mask) else prep.filtered
    if sig.shape[0] < 5:
        return _nan_dict(ACC_FEATURE_NAMES)

    mag = compute_acc_magnitude(sig)
    jerk = np.diff(mag) * fs if len(mag) > 1 else np.zeros(1)

    return {
        "acc_x_mean": float(np.mean(sig[:, 0])),
        "acc_y_mean": float(np.mean(sig[:, 1])),
        "acc_z_mean": float(np.mean(sig[:, 2])),
        "acc_x_std": float(np.std(sig[:, 0])),
        "acc_y_std": float(np.std(sig[:, 1])),
        "acc_z_std": float(np.std(sig[:, 2])),
        "acc_mag_mean": float(np.mean(mag)),
        "acc_mag_std": float(np.std(mag)),
        "acc_mag_ptp": float(np.ptp(mag)),
        "acc_mag_energy": float(np.mean(mag ** 2)),
        "acc_sma": float(np.mean(np.sum(np.abs(sig), axis=1))),
        "acc_jerk_rms": float(np.sqrt(np.mean(jerk ** 2))),
    }


def extract_window_features(window: SynchronisedWindow) -> Dict[str, float]:
    """Extract all available modality features for a synchronised window."""
    feats: Dict[str, float] = {}
    feats.update(extract_ecg_features(window.ecg, window.fs.get("ecg", 0.0)))
    feats.update(extract_ppg_features(window.ppg, window.fs.get("ppg", 0.0)))
    feats.update(extract_acc_features(window.acc, window.fs.get("acc", 0.0)))
    return feats


def extract_feature_vector(
    window: SynchronisedWindow,
    feature_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Return ordered 1D float64 feature vector for ``window``."""
    names = feature_names or ALL_FEATURE_NAMES
    feat_dict = extract_window_features(window)
    return np.array([feat_dict.get(name, float("nan")) for name in names], dtype=np.float64)
