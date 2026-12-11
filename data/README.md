# Dataset Acquisition and Management Guide

This project is designed around **real physiological recordings** and strictly prohibits fabricating physiological waveforms or silently replacing missing measurements with synthetic data.

---

## 1. Primary Dataset: WESAD (Wearable Stress and Affect Detection)

- **Reference**: P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, and K. Van Laerhoven, *"Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection,"* ACM ICMI, 2018.
- **Official Source**:
  - UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection>
  - Official Sciebo Mirror: <https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx>
- **Usage Conditions**: Academic and non-commercial research use (cite Schmidt et al., 2018).

### Subject Structure & Format
- **15 Subjects**: `S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S13, S14, S15, S16, S17` (`S1` and `S12` were excluded in the original study due to sensor malfunctions).
- **File Format**: Each subject folder contains `S<id>.pkl` (a Python pickle dictionary containing `signal` -> `chest` / `wrist` and `label`).

### Modalities & Sampling Frequencies Used in This Project
| Modality | Device | Channel Key in `.pkl` | Sampling Rate | Notes |
|---|---|---|---|---|
| **ECG** | Chest RespiBAN | `signal['chest']['ECG']` | **700 Hz** | Single-lead chest electrocardiogram |
| **PPG / BVP** | Wrist Empatica E4 | `signal['wrist']['BVP']` | **64 Hz** | Blood volume pulse |
| **Accelerometer** | Wrist Empatica E4 / Chest | `signal['wrist']['ACC']` / `signal['chest']['ACC']` | **32 Hz** (wrist) / **700 Hz** (chest) | 3-axis (X, Y, Z); wrist ACC in `1/64 g` |
| **Labels** | Synchronised | `label` | **700 Hz** | `1`: Baseline, `2`: Stress, `3`: Amusement, `4`: Meditation, `0/5/6/7`: Transient/Ignore |

### Expected Directory Layout
Download and extract `WESAD.zip` into `data/raw/WESAD/` so that the structure is:

```text
data/
└── raw/
    └── WESAD/
        ├── S2/
        │   └── S2.pkl
        ├── S3/
        │   └── S3.pkl
        ...
        └── S17/
            └── S17.pkl
```

---

## 2. Secondary Dataset (Optional ECG–PPG Validation): PhysioNet BIDMC

- **Source**: PhysioNet BIDMC PPG and Respiration Dataset (`bidmc`, accessible via `wfdb` Python package).
- **Modalities**: Synchronised **ECG** and **PPG** at **125 Hz** (53 eight-minute recordings).
- **Limitations**: Does **not** contain Accelerometer (ACC) or stress labels. Used strictly for ECG–PPG signal-quality and cross-modal reconstruction experiments, never as a substitute for WESAD multimodal stress classification.

---

## 3. Data Integrity & Leakage Rules

1. **Subject-Independent Splits**: All cross-validation uses Leave-One-Subject-Out (LOSO) or `GroupKFold` grouped by `subject_id`. Overlapping windows from the same subject never cross train/validation/test boundaries.
2. **Real vs. Simulated Distinction**: Raw dataset measurements are kept immutable. Artificially introduced missingness, noise, and reconstructed signals are explicitly tagged in metadata and never presented as genuine sensor readings.
