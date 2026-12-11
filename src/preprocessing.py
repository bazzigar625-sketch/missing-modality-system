"""Independent signal preprocessing, windowing, and train-only normalisation.

Each modality (ECG, PPG/BVP, ACC) is preprocessed independently at its own
sampling rate. Synchronisation is maintained by slicing time-aligned windows
``[t_start, t_end)`` in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

from src.data_loader import SubjectRecording


@dataclass
class PreprocessedSignal:
    """Result of preprocessing a single 1D or 2D physiological channel."""

    raw: Optional[np.ndarray]
    filtered: Optional[np.ndarray]
    valid_mask: np.ndarray
    valid_fraction: float
    fs: float
    is_usable: bool
    notes: List[str] = field(default_factory=list)


@dataclass
class SynchronisedWindow:
    """A time-aligned multimodal window from a single subject."""

    subject_id: str
    window_idx: int
    start_sec: float
    end_sec: float
    ecg: Optional[np.ndarray]
    ppg: Optional[np.ndarray]
    acc: Optional[np.ndarray]
    fs: Dict[str, float]
    label: Optional[int] = None
    label_purity: float = 0.0
    provenance: Dict[str, str] = field(
        default_factory=lambda: {"ecg": "genuine", "ppg": "genuine", "acc": "genuine"}
    )


def _validate_fs(fs: float, min_fs: float, modality: str) -> None:
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"{modality} sampling rate must be positive, got {fs}")
    if fs < min_fs:
        raise ValueError(
            f"{modality} sampling rate {fs} Hz is too low (minimum {min_fs} Hz required)."
        )


def _interpolate_isolated_nans(sig: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Identify non-finite samples and linearly interpolate only for filter stability.

    Returns ``(interpolated_signal, valid_mask, valid_fraction)``.
    The caller must still inspect ``valid_mask`` and ``valid_fraction`` so missing
    segments are never treated as genuine observations.
    """
    valid_mask = np.isfinite(sig)
    valid_fraction = float(np.mean(valid_mask)) if sig.size > 0 else 0.0
    if valid_fraction == 0.0:
        return sig.copy(), valid_mask, 0.0
    if valid_fraction == 1.0:
        return sig.copy(), valid_mask, 1.0

    idx = np.arange(len(sig))
    filled = sig.copy()
    filled[~valid_mask] = np.interp(idx[~valid_mask], idx[valid_mask], sig[valid_mask])
    return filled, valid_mask, valid_fraction


def _bandpass_sos(
    sig: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.99)
    if low >= high:
        raise ValueError(
            f"Incompatible bandpass cutoffs ({lowcut}-{highcut} Hz) for fs={fs} Hz."
        )
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    # sosfiltfilt requires length > padlen (3 * (2 * n_sections + 1))
    min_len = 3 * (2 * sos.shape[0] + 1) + 1
    if len(sig) < min_len:
        return sig.copy()
    return sosfiltfilt(sos, sig)


def preprocess_ecg(
    ecg: Optional[np.ndarray],
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    notch_freq: Optional[float] = None,
) -> PreprocessedSignal:
    """Preprocess an ECG signal independently."""
    if ecg is None or ecg.size == 0:
        return PreprocessedSignal(
            raw=None,
            filtered=None,
            valid_mask=np.zeros(0, dtype=bool),
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["ECG signal is missing or empty."],
        )

    _validate_fs(fs, min_fs=20.0, modality="ECG")
    arr = np.asarray(ecg, dtype=np.float64).reshape(-1)
    filled, valid_mask, valid_frac = _interpolate_isolated_nans(arr)
    notes: List[str] = []

    if valid_frac == 0.0:
        return PreprocessedSignal(
            raw=arr,
            filtered=None,
            valid_mask=valid_mask,
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["All ECG samples are NaN/Inf."],
        )

    if valid_frac < 1.0:
        notes.append(f"{(1.0 - valid_frac) * 100:.1f}% non-finite ECG samples detected.")

    effective_high = min(highcut, 0.45 * fs)
    if effective_high < highcut:
        notes.append(f"ECG highcut clamped from {highcut} Hz to {effective_high:.1f} Hz for fs={fs} Hz.")

    filtered = _bandpass_sos(filled, fs=fs, lowcut=lowcut, highcut=effective_high, order=4)

    if notch_freq is not None and 0 < notch_freq < 0.49 * fs and len(filtered) > 18:
        b, a = iirnotch(notch_freq / (0.5 * fs), Q=30.0)
        filtered = filtfilt(b, a, filtered)

    return PreprocessedSignal(
        raw=arr,
        filtered=filtered,
        valid_mask=valid_mask,
        valid_fraction=valid_frac,
        fs=fs,
        is_usable=valid_frac >= 0.5,
        notes=notes,
    )


def preprocess_ppg(
    ppg: Optional[np.ndarray],
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 8.0,
) -> PreprocessedSignal:
    """Preprocess a PPG/BVP signal independently."""
    if ppg is None or ppg.size == 0:
        return PreprocessedSignal(
            raw=None,
            filtered=None,
            valid_mask=np.zeros(0, dtype=bool),
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["PPG/BVP signal is missing or empty."],
        )

    _validate_fs(fs, min_fs=10.0, modality="PPG")
    arr = np.asarray(ppg, dtype=np.float64).reshape(-1)
    filled, valid_mask, valid_frac = _interpolate_isolated_nans(arr)
    notes: List[str] = []

    if valid_frac == 0.0:
        return PreprocessedSignal(
            raw=arr,
            filtered=None,
            valid_mask=valid_mask,
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["All PPG samples are NaN/Inf."],
        )

    if valid_frac < 1.0:
        notes.append(f"{(1.0 - valid_frac) * 100:.1f}% non-finite PPG samples detected.")

    effective_high = min(highcut, 0.45 * fs)
    filtered = _bandpass_sos(filled, fs=fs, lowcut=lowcut, highcut=effective_high, order=3)

    return PreprocessedSignal(
        raw=arr,
        filtered=filtered,
        valid_mask=valid_mask,
        valid_fraction=valid_frac,
        fs=fs,
        is_usable=valid_frac >= 0.5,
        notes=notes,
    )


def preprocess_acc(
    acc: Optional[np.ndarray],
    fs: float,
    highcut: Optional[float] = 10.0,
) -> PreprocessedSignal:
    """Preprocess 3-axis Accelerometer (X, Y, Z) independently."""
    if acc is None or acc.size == 0:
        return PreprocessedSignal(
            raw=None,
            filtered=None,
            valid_mask=np.zeros(0, dtype=bool),
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["Accelerometer signal is missing or empty."],
        )

    _validate_fs(fs, min_fs=5.0, modality="ACC")
    arr = np.asarray(acc, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"ACC must have shape (N, 3), got {arr.shape}")

    valid_mask = np.all(np.isfinite(arr), axis=1)
    valid_frac = float(np.mean(valid_mask))
    notes: List[str] = []

    if valid_frac == 0.0:
        return PreprocessedSignal(
            raw=arr,
            filtered=None,
            valid_mask=valid_mask,
            valid_fraction=0.0,
            fs=fs,
            is_usable=False,
            notes=["All ACC samples are NaN/Inf."],
        )

    if valid_frac < 1.0:
        notes.append(f"{(1.0 - valid_frac) * 100:.1f}% non-finite ACC frames detected.")

    filled = arr.copy()
    if valid_frac < 1.0:
        idx = np.arange(len(arr))
        for axis in range(3):
            filled[~valid_mask, axis] = np.interp(
                idx[~valid_mask], idx[valid_mask], arr[valid_mask, axis]
            )

    filtered = filled.copy()
    if highcut is not None and highcut < 0.45 * fs and len(filled) > 15:
        sos = butter(3, highcut / (0.5 * fs), btype="lowpass", output="sos")
        for axis in range(3):
            filtered[:, axis] = sosfiltfilt(sos, filled[:, axis])

    return PreprocessedSignal(
        raw=arr,
        filtered=filtered,
        valid_mask=valid_mask,
        valid_fraction=valid_frac,
        fs=fs,
        is_usable=valid_frac >= 0.5,
        notes=notes,
    )


def compute_acc_magnitude(acc: np.ndarray) -> np.ndarray:
    """Compute Euclidean acceleration magnitude sqrt(x^2 + y^2 + z^2)."""
    arr = np.asarray(acc, dtype=np.float64)
    return np.sqrt(np.sum(arr ** 2, axis=1))


def segment_multimodal_recording(
    recording: SubjectRecording,
    window_sec: float = 10.0,
    overlap: float = 0.5,
    valid_labels: Tuple[int, ...] = (1, 2, 3),
    min_label_purity: float = 0.8,
) -> List[SynchronisedWindow]:
    """Slice a SubjectRecording into synchronised time-aligned windows.

    Parameters
    ----------
    window_sec:
        Duration of each window in seconds.
    overlap:
        Fractional overlap in ``[0.0, 0.95)``.
    valid_labels:
        If ``recording.labels`` is present, only windows whose majority label is
        in ``valid_labels`` with at least ``min_label_purity`` are kept.
    """
    if window_sec <= 0:
        raise ValueError(f"window_sec must be positive, got {window_sec}")
    if not (0.0 <= overlap < 0.95):
        raise ValueError(f"overlap must be in [0.0, 0.95), got {overlap}")

    total_sec = recording.duration_sec
    if total_sec < window_sec:
        return []

    step_sec = window_sec * (1.0 - overlap)
    windows: List[SynchronisedWindow] = []

    t_start = 0.0
    win_idx = 0
    while t_start + window_sec <= total_sec + 1e-9:
        t_end = t_start + window_sec

        win_label: Optional[int] = None
        purity = 0.0
        if recording.labels is not None and recording.fs.get("label", 0) > 0:
            lfs = recording.fs["label"]
            l_start = int(round(t_start * lfs))
            l_end = int(round(t_end * lfs))
            seg_labels = recording.labels[l_start:l_end]
            if seg_labels.size == 0:
                t_start += step_sec
                continue
            vals, counts = np.unique(seg_labels, return_counts=True)
            best_idx = int(np.argmax(counts))
            win_label = int(vals[best_idx])
            purity = float(counts[best_idx] / seg_labels.size)
            if valid_labels and (win_label not in valid_labels or purity < min_label_purity):
                t_start += step_sec
                continue

        ecg_seg = None
        if recording.ecg is not None and recording.fs.get("ecg", 0) > 0:
            efs = recording.fs["ecg"]
            ecg_seg = recording.ecg[int(round(t_start * efs)) : int(round(t_end * efs))].copy()

        ppg_seg = None
        if recording.ppg is not None and recording.fs.get("ppg", 0) > 0:
            pfs = recording.fs["ppg"]
            ppg_seg = recording.ppg[int(round(t_start * pfs)) : int(round(t_end * pfs))].copy()

        acc_seg = None
        if recording.acc is not None and recording.fs.get("acc", 0) > 0:
            afs = recording.fs["acc"]
            acc_seg = recording.acc[int(round(t_start * afs)) : int(round(t_end * afs))].copy()

        windows.append(
            SynchronisedWindow(
                subject_id=recording.subject_id,
                window_idx=win_idx,
                start_sec=round(t_start, 3),
                end_sec=round(t_end, 3),
                ecg=ecg_seg,
                ppg=ppg_seg,
                acc=acc_seg,
                fs=dict(recording.fs),
                label=win_label,
                label_purity=purity,
            )
        )
        win_idx += 1
        t_start += step_sec

    return windows


class TrainOnlyNormaliser:
    """Standardises feature matrices using statistics fitted ONLY on training data."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "TrainOnlyNormaliser":
        X = np.asarray(X_train, dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
        self.std_ = np.nanstd(X, axis=0)
        self.std_ = np.where(np.isfinite(self.std_) & (self.std_ > 1e-8), self.std_, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyNormaliser must be fitted on training data before transform().")
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) / self.std_

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
