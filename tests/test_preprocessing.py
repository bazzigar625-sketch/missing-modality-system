"""Unit tests for independent signal preprocessing, windowing, and train-only normalisation."""

import numpy as np
import pytest

from src.data_loader import SubjectRecording
from src.preprocessing import (
    TrainOnlyNormaliser,
    preprocess_acc,
    preprocess_ecg,
    preprocess_ppg,
    segment_multimodal_recording,
)


def _make_clean_recording(duration_sec: float = 20.0) -> SubjectRecording:
    t_ecg = np.arange(int(duration_sec * 700)) / 700.0
    t_ppg = np.arange(int(duration_sec * 64)) / 64.0
    t_acc = np.arange(int(duration_sec * 32)) / 32.0

    ecg = np.sin(2 * np.pi * 1.2 * t_ecg) + 0.3 * np.sin(2 * np.pi * 10.0 * t_ecg)
    ppg = np.sin(2 * np.pi * 1.2 * t_ppg)
    acc = np.column_stack([
        0.1 * np.sin(2 * np.pi * 0.5 * t_acc),
        0.1 * np.cos(2 * np.pi * 0.5 * t_acc),
        np.ones_like(t_acc) + 0.05 * np.sin(2 * np.pi * 1.0 * t_acc),
    ])
    labels = np.ones(int(duration_sec * 700), dtype=np.int64)
    return SubjectRecording(
        subject_id="TEST_SUBJ",
        ecg=ecg,
        ppg=ppg,
        acc=acc,
        labels=labels,
        fs={"ecg": 700.0, "ppg": 64.0, "acc": 32.0, "label": 700.0},
    )


def test_preprocess_valid_signals():
    rec = _make_clean_recording(10.0)
    p_ecg = preprocess_ecg(rec.ecg, 700.0)
    p_ppg = preprocess_ppg(rec.ppg, 64.0)
    p_acc = preprocess_acc(rec.acc, 32.0)

    assert p_ecg.is_usable and p_ecg.valid_fraction == 1.0
    assert p_ppg.is_usable and p_ppg.valid_fraction == 1.0
    assert p_acc.is_usable and p_acc.valid_fraction == 1.0


def test_preprocess_handles_nan_and_missing():
    p_none = preprocess_ecg(None, 700.0)
    assert not p_none.is_usable
    assert p_none.valid_fraction == 0.0

    sig = np.sin(2 * np.pi * 1.2 * np.arange(7000) / 700.0)
    sig[:4200] = np.nan  # 60% missing -> unusable
    p_bad = preprocess_ecg(sig, 700.0)
    assert not p_bad.is_usable
    assert p_bad.valid_fraction < 0.5


def test_invalid_sampling_rates_raise():
    sig = np.ones(100)
    with pytest.raises(ValueError):
        preprocess_ecg(sig, 0.0)
    with pytest.raises(ValueError):
        preprocess_ecg(sig, 10.0)  # below minimum 20 Hz for ECG
    with pytest.raises(ValueError):
        preprocess_ppg(sig, -5.0)
    with pytest.raises(ValueError):
        preprocess_acc(np.ones((100, 3)), 2.0)  # below minimum 5 Hz


def test_synchronised_windowing_across_rates():
    rec = _make_clean_recording(20.0)
    windows = segment_multimodal_recording(rec, window_sec=10.0, overlap=0.5)
    assert len(windows) == 3  # [0-10], [5-15], [10-20]
    for w in windows:
        assert len(w.ecg) == 7000
        assert len(w.ppg) == 640
        assert w.acc.shape == (320, 3)
        assert w.label == 1


def test_train_only_normaliser():
    X_train = np.array([[10.0, 20.0], [20.0, 40.0]])
    X_test = np.array([[30.0, 60.0]])
    norm = TrainOnlyNormaliser().fit(X_train)
    X_tr = norm.transform(X_test)
    assert np.allclose(X_tr, np.array([[3.0, 3.0]]))
