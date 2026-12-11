"""Subject-independent evaluation metrics and missing-modality benchmark runner."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from src.model import (
    MODALITY_FEATURE_SLICES,
    CompleteMultimodalModel,
    LateFusionModel,
    ModalityDropoutModel,
)


EVAL_SCENARIOS: Dict[str, tuple[bool, bool, bool]] = {
    "Complete (ECG+PPG+ACC)": (True, True, True),
    "Missing ECG (PPG+ACC)": (False, True, True),
    "Missing PPG (ECG+ACC)": (True, False, True),
    "Missing ACC (ECG+PPG)": (True, True, False),
    "ECG Only": (True, False, False),
    "PPG Only": (False, True, False),
    "ACC Only": (False, False, True),
}


def mask_feature_matrix(
    X: np.ndarray,
    keep_ecg: bool = True,
    keep_ppg: bool = True,
    keep_acc: bool = True,
) -> np.ndarray:
    """Return a copy of ``X`` with disabled modalities set to ``np.nan``."""
    X_masked = np.array(X, dtype=np.float64, copy=True)
    if not keep_ecg:
        X_masked[:, MODALITY_FEATURE_SLICES["ecg"]] = np.nan
    if not keep_ppg:
        X_masked[:, MODALITY_FEATURE_SLICES["ppg"]] = np.nan
    if not keep_acc:
        X_masked[:, MODALITY_FEATURE_SLICES["acc"]] = np.nan
    return X_masked


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, Macro F1, Balanced Accuracy, CM, and AUROC."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    unique_labels = list(labels) if labels is not None else sorted(np.unique(y_t).tolist())

    metrics: Dict[str, Any] = {
        "n_samples": int(len(y_t)),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "precision_macro": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=unique_labels).tolist(),
        "labels": [int(c) for c in unique_labels],
        "auroc": None,
    }

    if y_proba is not None and len(unique_labels) >= 2:
        try:
            if len(unique_labels) == 2:
                pos_col = 1 if y_proba.shape[1] >= 2 else 0
                metrics["auroc"] = float(roc_auc_score(y_t, y_proba[:, pos_col]))
            else:
                metrics["auroc"] = float(
                    roc_auc_score(y_t, y_proba, multi_class="ovr", average="macro", labels=unique_labels)
                )
        except ValueError:
            metrics["auroc"] = None

    return metrics


def run_subject_independent_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    backbone: str = "random_forest",
    cv_mode: str = "loso",
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run subject-independent CV comparing Complete, Modality-Dropout, and Late-Fusion models.

    Parameters
    ----------
    X, y, groups:
        Feature matrix, integer labels, and subject IDs.
    cv_mode:
        ``"loso"`` (Leave-One-Subject-Out) or ``"group_kfold"``.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("Subject-independent validation requires at least 2 distinct subjects.")

    if cv_mode == "loso":
        splitter = LeaveOneGroupOut()
    else:
        k = min(n_splits, len(unique_groups))
        splitter = GroupKFold(n_splits=k)

    classes = sorted(np.unique(y).tolist())
    model_names = ["CompleteBaseline", "ModalityDropout", "LateFusion"]

    # Collect out-of-fold predictions per model and scenario
    oof_preds: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {s: [] for s in EVAL_SCENARIOS} for m in model_names
    }
    oof_probas: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {s: [] for s in EVAL_SCENARIOS} for m in model_names
    }
    oof_y_true: List[np.ndarray] = []

    for train_idx, test_idx in splitter.split(X, y, groups):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        oof_y_true.append(y_test)

        models = {
            "CompleteBaseline": CompleteMultimodalModel(backbone=backbone, seed=seed).fit(X_train, y_train),
            "ModalityDropout": ModalityDropoutModel(backbone=backbone, seed=seed).fit(X_train, y_train),
            "LateFusion": LateFusionModel(backbone=backbone, seed=seed).fit(X_train, y_train),
        }

        for scen_name, (k_ecg, k_ppg, k_acc) in EVAL_SCENARIOS.items():
            X_scen = mask_feature_matrix(X_test, keep_ecg=k_ecg, keep_ppg=k_ppg, keep_acc=k_acc)
            for m_name, mdl in models.items():
                probs = mdl.predict_proba(X_scen)
                # Align columns if a fold missed a rare class
                aligned = np.zeros((len(X_scen), len(classes)), dtype=np.float64)
                for c_idx, c_val in enumerate(mdl.classes_):
                    g_idx = classes.index(int(c_val))
                    aligned[:, g_idx] = probs[:, c_idx]
                preds = np.array([classes[i] for i in np.argmax(aligned, axis=1)])
                oof_preds[m_name][scen_name].append(preds)
                oof_probas[m_name][scen_name].append(aligned)

    y_all = np.concatenate(oof_y_true)
    results: Dict[str, Dict[str, Any]] = {m: {} for m in model_names}
    for m_name in model_names:
        for scen_name in EVAL_SCENARIOS:
            y_p = np.concatenate(oof_preds[m_name][scen_name])
            y_pr = np.vstack(oof_probas[m_name][scen_name])
            results[m_name][scen_name] = compute_classification_metrics(
                y_all, y_p, y_proba=y_pr, labels=classes
            )

    return {
        "cv_mode": cv_mode,
        "backbone": backbone,
        "n_subjects": int(len(unique_groups)),
        "n_samples": int(len(y_all)),
        "classes": classes,
        "results": results,
        "oof_y_true": y_all.tolist(),
        "oof_probas": {
            m: {s: np.vstack(oof_probas[m][s]).tolist() for s in EVAL_SCENARIOS}
            for m in model_names
        },
    }
