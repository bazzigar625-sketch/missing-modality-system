"""Selective prediction, risk-coverage evaluation, and validation-based threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.reliability import ReliabilityAssessment, ReliabilityPolicy, assess_reliability
from src.signal_quality import ModalityQualityReport


@dataclass
class SelectiveDecision:
    """Final reliability-aware decision for a single window."""

    predicted_label: Optional[int]
    probabilities: Optional[np.ndarray]
    reliability: ReliabilityAssessment
    abstained: bool


def evaluate_coverage_risk(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: List[int],
    thresholds: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Compute coverage, selective accuracy, selective risk, and abstention rate."""
    p = np.asarray(probs, dtype=np.float64)
    y_t = np.asarray(y_true)
    confidences = np.max(p, axis=1)
    preds = np.array([classes[i] for i in np.argmax(p, axis=1)])
    correct = (preds == y_t).astype(np.float64)

    if thresholds is None:
        thresholds = np.linspace(0.30, 0.95, 14)

    curve: List[Dict[str, float]] = []
    n = len(y_t)
    for thr in thresholds:
        accepted = confidences >= thr
        cov = float(np.mean(accepted)) if n > 0 else 0.0
        abst = 1.0 - cov
        if np.any(accepted):
            sel_acc = float(np.mean(correct[accepted]))
            sel_risk = 1.0 - sel_acc
        else:
            sel_acc = float("nan")
            sel_risk = float("nan")
        curve.append(
            {
                "threshold": float(round(float(thr), 4)),
                "coverage": cov,
                "abstention_rate": abst,
                "selective_accuracy": sel_acc,
                "selective_risk": sel_risk,
            }
        )
    return curve


def calibrate_abstention_threshold(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    classes: List[int],
    target_risk: float = 0.20,
    min_coverage: float = 0.25,
) -> Dict[str, Any]:
    """Select confidence threshold on validation data to control selective risk.

    Chooses the lowest confidence threshold whose validation selective risk is
    <= ``target_risk`` while maintaining at least ``min_coverage``. If no
    threshold meets ``target_risk``, chooses the threshold minimising risk among
    those with ``coverage >= min_coverage``.
    """
    curve = evaluate_coverage_risk(
        y_val, probs_val, classes, thresholds=np.linspace(0.30, 0.95, 27)
    )
    feasible = [
        pt for pt in curve
        if np.isfinite(pt["selective_risk"])
        and pt["coverage"] >= min_coverage
        and pt["selective_risk"] <= target_risk
    ]
    if feasible:
        chosen = max(feasible, key=lambda pt: pt["coverage"])
        note = f"Selected threshold={chosen['threshold']:.2f} meeting target risk <= {target_risk:.2f}."
    else:
        valid_cov = [
            pt for pt in curve
            if np.isfinite(pt["selective_risk"]) and pt["coverage"] >= min_coverage
        ]
        if valid_cov:
            chosen = min(valid_cov, key=lambda pt: pt["selective_risk"])
            note = (
                f"Target risk {target_risk:.2f} not achievable at min_coverage={min_coverage:.2f}; "
                f"selected minimum-risk threshold={chosen['threshold']:.2f}."
            )
        else:
            chosen = curve[0]
            note = "Fallback to lowest threshold due to insufficient validation coverage."

    return {
        "threshold": chosen["threshold"],
        "val_coverage": chosen["coverage"],
        "val_selective_risk": chosen["selective_risk"],
        "val_selective_accuracy": chosen["selective_accuracy"],
        "note": note,
        "curve": curve,
    }


def selective_predict_window(
    quality_reports: Dict[str, ModalityQualityReport],
    probabilities: Optional[np.ndarray],
    classes: Optional[List[int]],
    policy: Optional[ReliabilityPolicy] = None,
) -> SelectiveDecision:
    """Make a reliability-aware decision: return prediction or abstain safely."""
    rel = assess_reliability(
        quality_reports=quality_reports,
        probabilities=probabilities,
        policy=policy,
    )

    if not rel.prediction_permitted or probabilities is None or not classes:
        return SelectiveDecision(
            predicted_label=None,
            probabilities=probabilities,
            reliability=rel,
            abstained=True,
        )

    best_idx = int(np.argmax(probabilities))
    return SelectiveDecision(
        predicted_label=int(classes[best_idx]),
        probabilities=probabilities,
        reliability=rel,
        abstained=False,
    )
