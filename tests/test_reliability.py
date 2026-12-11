"""Unit tests for reliability assessment, abstention, and missing-modality ML resilience."""

import numpy as np

from src.model import CompleteMultimodalModel, LateFusionModel, ModalityDropoutModel
from src.reliability import ReliabilityOutcome, ReliabilityPolicy, assess_reliability
from src.selective_prediction import selective_predict_window
from src.signal_quality import ModalityQualityReport, QualityStatus


def _rep(mod: str, status: QualityStatus, score: float, missing: float = 0.0) -> ModalityQualityReport:
    return ModalityQualityReport(
        modality=mod, status=status, score=score, missing_ratio=missing, reasons=[status.value]
    )


def test_reliability_outcomes():
    pol = ReliabilityPolicy(confidence_threshold=0.60)

    # 1. All GOOD + high confidence -> RELIABLE ANALYSIS
    sqa_good = {
        "ecg": _rep("ecg", QualityStatus.GOOD, 0.95),
        "ppg": _rep("ppg", QualityStatus.GOOD, 0.90),
        "acc": _rep("acc", QualityStatus.GOOD, 0.92),
    }
    rel1 = assess_reliability(sqa_good, probabilities=np.array([0.85, 0.15]), policy=pol)
    assert rel1.outcome == ReliabilityOutcome.RELIABLE_ANALYSIS
    assert rel1.prediction_permitted

    # 2. Missing PPG, ECG+ACC GOOD -> DEGRADED ANALYSIS
    sqa_deg = {
        "ecg": _rep("ecg", QualityStatus.GOOD, 0.95),
        "ppg": _rep("ppg", QualityStatus.UNAVAILABLE, 0.0, 1.0),
        "acc": _rep("acc", QualityStatus.GOOD, 0.90),
    }
    rel2 = assess_reliability(sqa_deg, probabilities=np.array([0.80, 0.20]), policy=pol)
    assert rel2.outcome == ReliabilityOutcome.DEGRADED_ANALYSIS
    assert rel2.prediction_permitted

    # 3. Only ACC available (no cardiac modality) -> INSUFFICIENT INFORMATION (Abstain)
    sqa_acc_only = {
        "ecg": _rep("ecg", QualityStatus.UNAVAILABLE, 0.0, 1.0),
        "ppg": _rep("ppg", QualityStatus.UNAVAILABLE, 0.0, 1.0),
        "acc": _rep("acc", QualityStatus.GOOD, 0.90),
    }
    rel3 = assess_reliability(sqa_acc_only, probabilities=np.array([0.95, 0.05]), policy=pol)
    assert rel3.outcome == ReliabilityOutcome.INSUFFICIENT_INFORMATION
    assert not rel3.prediction_permitted

    # 4. All UNAVAILABLE even with high model confidence -> SYSTEM UNAVAILABLE
    sqa_fail = {
        "ecg": _rep("ecg", QualityStatus.UNAVAILABLE, 0.0, 1.0),
        "ppg": _rep("ppg", QualityStatus.UNAVAILABLE, 0.0, 1.0),
        "acc": _rep("acc", QualityStatus.UNAVAILABLE, 0.0, 1.0),
    }
    rel4 = assess_reliability(sqa_fail, probabilities=np.array([0.99, 0.01]), policy=pol)
    assert rel4.outcome == ReliabilityOutcome.SYSTEM_UNAVAILABLE
    assert not rel4.prediction_permitted

    # 5. All GOOD but low model confidence -> INSUFFICIENT INFORMATION (Abstain)
    dec5 = selective_predict_window(sqa_good, probabilities=np.array([0.52, 0.48]), classes=[1, 2], policy=pol)
    assert dec5.abstained
    assert dec5.predicted_label is None


def test_ml_models_handle_missing_modalities_without_crashing():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(60, 31))
    y_train = np.array([1] * 30 + [2] * 30)

    X_test = rng.normal(size=(10, 31))
    # Simulate missing ECG (first 10 features) and missing PPG (next 9 features)
    X_test[:, :19] = np.nan

    for cls in (CompleteMultimodalModel, ModalityDropoutModel, LateFusionModel):
        mdl = cls(backbone="logistic_regression", seed=42).fit(X_train, y_train)
        probs = mdl.predict_proba(X_test)
        assert probs.shape == (10, 2)
        assert np.all(np.isfinite(probs))
