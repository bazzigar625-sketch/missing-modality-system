"""Dataset discovery and loading utilities for WESAD and optional PhysioNet BIDMC.

This module strictly loads genuine physiological recordings and never fabricates
sensor waveforms or silently replaces missing channels.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


WESAD_SUBJECTS: List[str] = [
    "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
    "S10", "S11", "S13", "S14", "S15", "S16", "S17",
]

WESAD_SAMPLING_RATES: Dict[str, float] = {
    "ecg": 700.0,
    "ppg": 64.0,
    "acc_wrist": 32.0,
    "acc_chest": 700.0,
    "label": 700.0,
}

WESAD_LABEL_NAMES: Dict[int, str] = {
    0: "Transient",
    1: "Baseline",
    2: "Stress",
    3: "Amusement",
    4: "Meditation",
}

# Standard binary/3-class evaluation subsets used in WESAD literature
WESAD_VALID_LABELS = (1, 2, 3)


@dataclass
class SubjectRecording:
    """Container for a single subject's synchronised multimodal recording."""

    subject_id: str
    ecg: Optional[np.ndarray]
    ppg: Optional[np.ndarray]
    acc: Optional[np.ndarray]
    labels: Optional[np.ndarray]
    fs: Dict[str, float]
    source: str = "WESAD"
    acc_source: str = "wrist"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        """Return the minimum available modality duration in seconds."""
        durations: List[float] = []
        if self.ecg is not None and self.fs.get("ecg", 0) > 0:
            durations.append(len(self.ecg) / self.fs["ecg"])
        if self.ppg is not None and self.fs.get("ppg", 0) > 0:
            durations.append(len(self.ppg) / self.fs["ppg"])
        if self.acc is not None and self.fs.get("acc", 0) > 0:
            durations.append(len(self.acc) / self.fs["acc"])
        return min(durations) if durations else 0.0


def discover_wesad_subjects(wesad_root: Path | str = "data/raw/WESAD") -> List[str]:
    """Return sorted list of available WESAD subject IDs found under ``wesad_root``."""
    root = Path(wesad_root)
    if not root.exists():
        return []

    found: List[str] = []
    for subj_dir in root.iterdir():
        if subj_dir.is_dir() and (subj_dir / f"{subj_dir.name}.pkl").is_file():
            found.append(subj_dir.name)

    def _sort_key(sid: str) -> tuple[int, str]:
        digits = "".join(ch for ch in sid if ch.isdigit())
        return (int(digits) if digits else 9999, sid)

    return sorted(found, key=_sort_key)


def get_dataset_status(data_root: Path | str = "data/raw") -> Dict[str, Any]:
    """Inspect ``data_root`` and report available real datasets without fabricating data."""
    root = Path(data_root)
    wesad_dir = root / "WESAD"
    wesad_subjects = discover_wesad_subjects(wesad_dir)

    bidmc_dir = root / "BIDMC"
    bidmc_records: List[str] = []
    if bidmc_dir.exists():
        bidmc_records = sorted(p.stem for p in bidmc_dir.glob("*.hea"))

    return {
        "wesad_available": len(wesad_subjects) > 0,
        "wesad_path": str(wesad_dir),
        "wesad_subjects": wesad_subjects,
        "wesad_subject_count": len(wesad_subjects),
        "bidmc_available": len(bidmc_records) > 0,
        "bidmc_path": str(bidmc_dir),
        "bidmc_records": bidmc_records,
    }


def load_wesad_subject(
    subject_path: Path | str,
    acc_source: str = "wrist",
    max_duration_sec: Optional[float] = None,
) -> SubjectRecording:
    """Load a single WESAD subject ``.pkl`` file.

    Parameters
    ----------
    subject_path:
        Either the subject directory (e.g. ``data/raw/WESAD/S2``) or the ``.pkl`` file.
    acc_source:
        ``"wrist"`` (Empatica E4 @ 32 Hz) or ``"chest"`` (RespiBAN @ 700 Hz).
    max_duration_sec:
        Optional cap in seconds from the start of the recording (useful for quick inspection).
    """
    if acc_source not in ("wrist", "chest"):
        raise ValueError(f"acc_source must be 'wrist' or 'chest', got {acc_source!r}")

    path = Path(subject_path)
    if path.is_dir():
        pkl_path = path / f"{path.name}.pkl"
        subject_id = path.name
    else:
        pkl_path = path
        subject_id = path.stem

    if not pkl_path.is_file():
        raise FileNotFoundError(f"WESAD pickle file not found: {pkl_path}")

    with pkl_path.open("rb") as f:
        raw = pickle.load(f, encoding="latin1")

    signal = raw.get("signal", {})
    chest = signal.get("chest", {})
    wrist = signal.get("wrist", {})

    ecg: Optional[np.ndarray] = None
    if "ECG" in chest:
        ecg = np.asarray(chest["ECG"], dtype=np.float64).reshape(-1)

    ppg: Optional[np.ndarray] = None
    if "BVP" in wrist:
        ppg = np.asarray(wrist["BVP"], dtype=np.float64).reshape(-1)

    acc: Optional[np.ndarray] = None
    acc_fs = WESAD_SAMPLING_RATES["acc_wrist"] if acc_source == "wrist" else WESAD_SAMPLING_RATES["acc_chest"]
    acc_dict = wrist if acc_source == "wrist" else chest
    if "ACC" in acc_dict:
        acc_arr = np.asarray(acc_dict["ACC"], dtype=np.float64)
        if acc_arr.ndim == 2 and acc_arr.shape[1] == 3:
            acc = acc_arr
        elif acc_arr.ndim == 2 and acc_arr.shape[0] == 3:
            acc = acc_arr.T

    labels: Optional[np.ndarray] = None
    if "label" in raw:
        labels = np.asarray(raw["label"], dtype=np.int64).reshape(-1)

    fs_map = {
        "ecg": WESAD_SAMPLING_RATES["ecg"],
        "ppg": WESAD_SAMPLING_RATES["ppg"],
        "acc": acc_fs,
        "label": WESAD_SAMPLING_RATES["label"],
    }

    if max_duration_sec is not None and max_duration_sec > 0:
        if ecg is not None:
            ecg = ecg[: int(max_duration_sec * fs_map["ecg"])]
        if ppg is not None:
            ppg = ppg[: int(max_duration_sec * fs_map["ppg"])]
        if acc is not None:
            acc = acc[: int(max_duration_sec * fs_map["acc"])]
        if labels is not None:
            labels = labels[: int(max_duration_sec * fs_map["label"])]

    durations = {}
    if ecg is not None:
        durations["ecg"] = len(ecg) / fs_map["ecg"]
    if ppg is not None:
        durations["ppg"] = len(ppg) / fs_map["ppg"]
    if acc is not None:
        durations["acc"] = len(acc) / fs_map["acc"]
    if labels is not None:
        durations["label"] = len(labels) / fs_map["label"]

    return SubjectRecording(
        subject_id=str(raw.get("subject", subject_id)),
        ecg=ecg,
        ppg=ppg,
        acc=acc,
        labels=labels,
        fs=fs_map,
        source="WESAD",
        acc_source=acc_source,
        metadata={
            "pkl_path": str(pkl_path),
            "modality_durations_sec": durations,
        },
    )


def load_bidmc_record(
    record_name: str,
    data_dir: Optional[Path | str] = None,
    pn_dir: str = "bidmc",
) -> SubjectRecording:
    """Load an ECG + PPG record from PhysioNet BIDMC via ``wfdb``.

    Note: BIDMC contains ECG and PPG at 125 Hz, but does NOT contain Accelerometer
    or stress labels. Those fields remain ``None``.
    """
    try:
        import wfdb
    except ImportError as exc:
        raise ImportError(
            "The 'wfdb' package is required to load PhysioNet BIDMC records. "
            "Install it with: pip install wfdb"
        ) from exc

    if data_dir is not None:
        rec = wfdb.rdrecord(str(Path(data_dir) / record_name))
    else:
        rec = wfdb.rdrecord(record_name, pn_dir=pn_dir)

    sig_names = [s.upper() for s in (rec.sig_name or [])]
    signals = np.asarray(rec.p_signal, dtype=np.float64)
    fs_val = float(rec.fs)

    ecg = None
    ppg = None
    for idx, name in enumerate(sig_names):
        if ecg is None and ("ECG" in name or "II" == name or "V" == name):
            ecg = signals[:, idx]
        if ppg is None and ("PLETH" in name or "PPG" in name):
            ppg = signals[:, idx]

    return SubjectRecording(
        subject_id=record_name,
        ecg=ecg,
        ppg=ppg,
        acc=None,
        labels=None,
        fs={"ecg": fs_val, "ppg": fs_val, "acc": 0.0, "label": 0.0},
        source="BIDMC",
        acc_source="none",
        metadata={"sig_names": rec.sig_name, "note": "No ACC or stress labels in BIDMC."},
    )
