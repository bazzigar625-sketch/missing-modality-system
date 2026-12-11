# Methodology & Reliability-Aware Decision Making

## 1. Independent Signal Preprocessing & Synchronisation
- **ECG (700 Hz in WESAD)**: 4th-order zero-phase Butterworth bandpass (`0.5–40 Hz`).
- **PPG/BVP (64 Hz in WESAD)**: 3rd-order zero-phase Butterworth bandpass (`0.5–8 Hz`).
- **Accelerometer (32 Hz wrist / 700 Hz chest)**: Per-axis low-pass (`10 Hz`) + Euclidean magnitude.
- **Windowing**: Time-aligned `[t_start, t_end)` slicing respects each modality's native sampling rate without resampling artefacts.
- **Leakage Prevention**: All splits use Leave-One-Subject-Out (LOSO) or `GroupKFold` grouped by `subject_id`, and `StandardScaler` / `SimpleImputer` parameters are fitted strictly on training subjects.

## 2. Missing-Modality & Degradation Simulation
- **Scenarios A–F**: Complete data, Missing ECG, Missing PPG, Missing ACC, Single-Modality Only, Complete Failure.
- **Degradations**: Gaussian noise, amplitude reduction, contiguous dropout (`np.nan`), flatline/stuck sensor, random missing segments, and invalid/spike corruption.
- **Non-Zero Missingness**: Missing values are represented as `None` or `np.nan`, never `0.0`.

## 3. Signal Quality Assessment (SQA) & Limitations
Each modality is scored independently (`GOOD`, `DEGRADED`, `UNAVAILABLE`) using missing-sample ratio, sub-window flatline fraction, discontinuity rate, spectral band-power ratios, saturation, and PPG autocorrelation periodicity.

**Limitations**:
- Heuristic SQA checks detect *technical* integrity (flatlines, noise, dropouts, saturation), **not** clinical validity or sensor placement accuracy.
- Band-power thresholds assume typical resting/moderate-activity cardiac bands and may penalise vigorous motion.

## 4. Machine Learning & Selective Prediction
- **Models Compared**:
  - `CompleteBaseline`: Concatenated features + median imputation (degrades when modalities drop out).
  - `ModalityDropout`: Trained with random modality-dropout augmentation + explicit binary availability mask `[m_ecg, m_ppg, m_acc]`.
  - `LateFusion`: Independent per-modality classifiers fused only over available modalities.
  - `CrossModalFeatureReconstructor` (optional): Ridge regression reconstructing missing modality features from remaining modalities, always tagged `provenance='reconstructed'`.
- **Selective Prediction**: Thresholds are calibrated on validation probabilities (`calibrate_abstention_threshold`) to bound selective risk rather than chosen arbitrarily.
