"""Uncertainty quantification and probability calibration utilities.

All calibration parameters (e.g. temperature scaling) must be fitted strictly
on validation data and never on the final test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class CalibrationReport:
    ece: float
    brier_score: float
    nll: float
    bin_confidences: List[float]
    bin_accuracies: List[float]
    bin_counts: List[int]


def predictive_entropy(probs: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Compute Shannon entropy (optionally normalised to [0, 1]) per sample."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    ent = -np.sum(p * np.log(p), axis=1)
    if normalise and p.shape[1] > 1:
        ent = ent / np.log(p.shape[1])
    return ent


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: List[int],
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute Expected Calibration Error (ECE), Brier Score, NLL, and reliability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y_idx = np.array([classes.index(int(y)) for y in y_true], dtype=np.int64)

    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accuracies = (preds == y_idx).astype(np.float64)

    # NLL
    nll = float(-np.mean(np.log(p[np.arange(len(y_idx)), y_idx])))

    # Multi-class Brier score
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))

    # ECE
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs: List[float] = []
    bin_accs: List[float] = []
    bin_cnts: List[int] = []
    n = len(y_idx)

    for b in range(n_bins):
        if b == 0:
            mask = (confidences >= bin_edges[b]) & (confidences <= bin_edges[b + 1])
        else:
            mask = (confidences > bin_edges[b]) & (confidences <= bin_edges[b + 1])
        cnt = int(np.sum(mask))
        bin_cnts.append(cnt)
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bin_confs.append(avg_conf)
            bin_accs.append(avg_acc)
        else:
            bin_confs.append(float((bin_edges[b] + bin_edges[b + 1]) / 2.0))
            bin_accs.append(0.0)

    return CalibrationReport(
        ece=float(ece),
        brier_score=brier,
        nll=nll,
        bin_confidences=bin_confs,
        bin_accuracies=bin_accs,
        bin_counts=bin_cnts,
    )


def fit_temperature_scaler(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    classes: List[int],
) -> float:
    """Fit temperature T > 0 on validation probabilities by minimising NLL."""
    p = np.clip(np.asarray(probs_val, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(p)
    y_idx = np.array([classes.index(int(y)) for y in y_val], dtype=np.int64)

    def _nll(temp: float) -> float:
        scaled = logits / temp
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        sm = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(sm[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    res = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature T to probability matrix."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(p) / max(temperature, 1e-3)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)
