"""Machine learning models for missing-modality resilience experiments.

Implements:
- Model A/B: Complete Multimodal Baseline (LogisticRegression / RandomForest)
- Model C: Modality-Dropout Resilient Classifier (with explicit availability mask)
- Model D: Modality-Specific Late-Fusion Classifier (uses only available modalities)
- Optional Cross-Modal Feature Reconstructor (kept strictly separate from genuine data)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import (
    ACC_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    ECG_FEATURE_NAMES,
    PPG_FEATURE_NAMES,
)


MODALITY_FEATURE_SLICES: Dict[str, slice] = {
    "ecg": slice(0, len(ECG_FEATURE_NAMES)),
    "ppg": slice(len(ECG_FEATURE_NAMES), len(ECG_FEATURE_NAMES) + len(PPG_FEATURE_NAMES)),
    "acc": slice(
        len(ECG_FEATURE_NAMES) + len(PPG_FEATURE_NAMES),
        len(ALL_FEATURE_NAMES),
    ),
}


def _make_classifier(backbone: str, seed: int) -> object:
    if backbone == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if backbone == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported backbone: {backbone!r}")


def _availability_mask_from_features(X: np.ndarray) -> np.ndarray:
    """Return binary availability matrix (N, 3) for [ecg, ppg, acc] from NaN patterns."""
    masks = np.zeros((X.shape[0], 3), dtype=np.float64)
    for idx, mod in enumerate(("ecg", "ppg", "acc")):
        sl = MODALITY_FEATURE_SLICES[mod]
        # A modality is considered present in a row if at least one of its features is finite
        masks[:, idx] = np.any(np.isfinite(X[:, sl]), axis=1).astype(np.float64)
    return masks


class CompleteMultimodalModel:
    """Model A/B: Trained on complete multimodal data with train-only imputer & scaler."""

    def __init__(self, backbone: str = "random_forest", seed: int = 42) -> None:
        self.backbone = backbone
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.clf = _make_classifier(backbone, seed)
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "CompleteMultimodalModel":
        X_imp = self.imputer.fit_transform(X_train)
        X_scaled = self.scaler.fit_transform(X_imp)
        self.clf.fit(X_scaled, y_train)
        self.classes_ = np.asarray(self.clf.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)
        return self.clf.predict_proba(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class ModalityDropoutModel:
    """Model C: Trained with simulated random modality-dropout augmentation + availability mask."""

    def __init__(
        self,
        backbone: str = "random_forest",
        dropout_prob: float = 0.5,
        n_augment: int = 2,
        seed: int = 42,
    ) -> None:
        self.backbone = backbone
        self.dropout_prob = dropout_prob
        self.n_augment = n_augment
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.clf = _make_classifier(backbone, seed)
        self.classes_: Optional[np.ndarray] = None

    def _augment_with_dropout(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        X_list = [X.copy()]
        y_list = [y.copy()]

        # Possible non-empty subsets of (ecg, ppg, acc)
        subsets = [
            (True, True, True),
            (False, True, True),
            (True, False, True),
            (True, True, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ]

        for _ in range(self.n_augment):
            X_aug = X.copy()
            for i in range(len(X_aug)):
                if rng.random() < self.dropout_prob:
                    keep = subsets[int(rng.integers(1, len(subsets)))]
                    for mod_idx, mod in enumerate(("ecg", "ppg", "acc")):
                        if not keep[mod_idx]:
                            X_aug[i, MODALITY_FEATURE_SLICES[mod]] = np.nan
            X_list.append(X_aug)
            y_list.append(y.copy())

        return np.vstack(X_list), np.concatenate(y_list)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "ModalityDropoutModel":
        X_aug, y_aug = self._augment_with_dropout(X_train, y_train)
        masks = _availability_mask_from_features(X_aug)
        X_imp = self.imputer.fit_transform(X_aug)
        X_scaled = self.scaler.fit_transform(X_imp)
        X_full = np.hstack([X_scaled, masks])
        self.clf.fit(X_full, y_aug)
        self.classes_ = np.asarray(self.clf.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        masks = _availability_mask_from_features(X)
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)
        X_full = np.hstack([X_scaled, masks])
        return self.clf.predict_proba(X_full)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class LateFusionModel:
    """Model D: Trains independent classifiers per modality and fuses only available ones."""

    def __init__(self, backbone: str = "random_forest", seed: int = 42) -> None:
        self.backbone = backbone
        self.seed = seed
        self.models: Dict[str, Tuple[SimpleImputer, StandardScaler, object]] = {}
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LateFusionModel":
        self.classes_ = np.unique(y_train)
        for mod, sl in MODALITY_FEATURE_SLICES.items():
            X_mod = X_train[:, sl]
            valid_rows = np.any(np.isfinite(X_mod), axis=1)
            if np.sum(valid_rows) < 5:
                continue
            imp = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            clf = _make_classifier(self.backbone, self.seed)
            X_fit = scaler.fit_transform(imp.fit_transform(X_mod[valid_rows]))
            clf.fit(X_fit, y_train[valid_rows])
            self.models[mod] = (imp, scaler, clf)
        return self

    def predict_proba(
        self,
        X: np.ndarray,
        modality_weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("LateFusionModel must be fitted before predict_proba().")

        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        fused = np.zeros((n_samples, n_classes), dtype=np.float64)
        weights_cfg = modality_weights or {"ecg": 1.0, "ppg": 1.0, "acc": 0.7}

        for i in range(n_samples):
            total_w = 0.0
            prob_sum = np.zeros(n_classes, dtype=np.float64)
            for mod, (imp, scaler, clf) in self.models.items():
                sl = MODALITY_FEATURE_SLICES[mod]
                x_row = X[i : i + 1, sl]
                if not np.any(np.isfinite(x_row)):
                    continue
                x_tr = scaler.transform(imp.transform(x_row))
                p = clf.predict_proba(x_tr)[0]
                # Align to global classes_
                aligned = np.zeros(n_classes, dtype=np.float64)
                for c_idx, c_val in enumerate(clf.classes_):
                    global_idx = int(np.where(self.classes_ == c_val)[0][0])
                    aligned[global_idx] = p[c_idx]
                w = weights_cfg.get(mod, 1.0)
                prob_sum += w * aligned
                total_w += w

            if total_w > 0:
                fused[i] = prob_sum / total_w
            else:
                # No modality available -> uniform maximum-entropy distribution
                fused[i] = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)

        return fused

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


@dataclass
class ReconstructionReport:
    """Evaluation of optional cross-modal feature reconstruction."""

    target_modality: str
    source_modalities: List[str]
    mae: float
    rmse: float
    pearson_r: float
    provenance: str = "reconstructed"


class CrossModalFeatureReconstructor:
    """Optional experiment: reconstruct missing modality features from remaining modalities.

    Reconstructed features are ALWAYS kept separate from genuine sensor readings
    and tagged with ``provenance='reconstructed'``.
    """

    def __init__(self, target_modality: str = "ecg", alpha: float = 1.0) -> None:
        if target_modality not in MODALITY_FEATURE_SLICES:
            raise ValueError(f"Unknown target_modality: {target_modality}")
        self.target_modality = target_modality
        self.source_modalities = [m for m in ("ecg", "ppg", "acc") if m != target_modality]
        self.alpha = alpha
        self.src_imputer = SimpleImputer(strategy="median")
        self.src_scaler = StandardScaler()
        self.tgt_imputer = SimpleImputer(strategy="median")
        self.regressor = Ridge(alpha=alpha)

    def _extract_source(self, X: np.ndarray) -> np.ndarray:
        parts = [X[:, MODALITY_FEATURE_SLICES[m]] for m in self.source_modalities]
        return np.hstack(parts)

    def fit(self, X_train: np.ndarray) -> "CrossModalFeatureReconstructor":
        X_src = self.src_scaler.fit_transform(self.src_imputer.fit_transform(self._extract_source(X_train)))
        Y_tgt = self.tgt_imputer.fit_transform(X_train[:, MODALITY_FEATURE_SLICES[self.target_modality]])
        self.regressor.fit(X_src, Y_tgt)
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        X_src = self.src_scaler.transform(self.src_imputer.transform(self._extract_source(X)))
        return self.regressor.predict(X_src)

    def evaluate(self, X_test: np.ndarray) -> ReconstructionReport:
        Y_true = self.tgt_imputer.transform(X_test[:, MODALITY_FEATURE_SLICES[self.target_modality]])
        Y_pred = self.reconstruct(X_test)
        err = Y_pred - Y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        flat_true = Y_true.ravel()
        flat_pred = Y_pred.ravel()
        if np.std(flat_true) > 1e-8 and np.std(flat_pred) > 1e-8:
            r = float(np.corrcoef(flat_true, flat_pred)[0, 1])
        else:
            r = 0.0
        return ReconstructionReport(
            target_modality=self.target_modality,
            source_modalities=self.source_modalities,
            mae=mae,
            rmse=rmse,
            pearson_r=r,
        )
