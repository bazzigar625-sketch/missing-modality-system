# Missing-Modality Resilient Physiological Monitoring System with Reliability-Aware Decision Making

An academic research prototype investigating how multimodal physiological monitoring systems behave when **ECG**, **PPG/BVP**, or **Accelerometer (ACC)** streams become unavailable, partially missing, or corrupted — and how **technical signal quality assessment (SQA)** and **calibrated selective prediction** enable safe abstention when evidence is insufficient.

> **Disclaimer:** This is an academic research prototype, **NOT** a clinical diagnostic or treatment system.

---

## Project Structure

```text
Missing_modality/
├── app.py                        # 7-page Streamlit research dashboard
├── requirements.txt              # Python dependencies
├── data/
│   ├── README.md                 # WESAD & PhysioNet BIDMC acquisition guide
│   ├── raw/                      # Place WESAD/S2/S2.pkl ... here
│   └── processed/
├── src/
│   ├── data_loader.py            # WESAD (.pkl) & BIDMC (wfdb) loaders
│   ├── preprocessing.py          # Independent filtering, windowing, train-only scaler
│   ├── feature_extraction.py     # Per-modality ECG, PPG, ACC features (NaN when missing)
│   ├── missing_modality.py       # Scenarios A–F & 6 degradation modes
│   ├── signal_quality.py         # Independent SQA (GOOD / DEGRADED / UNAVAILABLE)
│   ├── reliability.py            # Evidence gating (separates SQA from model confidence)
│   ├── model.py                  # Complete, Modality-Dropout, Late-Fusion & Reconstructor
│   ├── evaluation.py             # Subject-independent LOSO / GroupKFold benchmark
│   ├── uncertainty.py            # ECE, Brier, NLL, entropy, temperature scaling
│   ├── selective_prediction.py   # Risk-coverage curves & validation threshold calibration
│   └── history_db.py             # SQLite persistence for events & experiments
├── dashboard/                    # 7 modular Streamlit pages
├── tests/                        # Pytest verification suite
└── docs/                         # Architecture, methodology, and results documentation
```

---

## Installation

```bash
python -m pip install -r requirements.txt
```

## Dataset Setup

Follow [data/README.md](data/README.md) to download **WESAD** and place subjects under `data/raw/WESAD/S2/S2.pkl` through `S17/S17.pkl`.

## Running the Dashboard & Tests

```bash
# Run automated verification tests
python -m pytest -v

# Launch the 7-page Streamlit research dashboard
python -m streamlit run app.py
```

## Why the System May Abstain

Standard classifiers always output a class label, even when a sensor is disconnected, flatlined, or heavily corrupted. This system separates **technical signal quality** from **model confidence** and outputs one of four decisions:

1. `RELIABLE ANALYSIS` — All modalities pass SQA and calibrated confidence thresholds.
2. `DEGRADED ANALYSIS` — One or more modalities are missing/degraded, but minimum physiological evidence and calibrated confidence are still met.
3. `INSUFFICIENT INFORMATION` — Evidence requirements fail (e.g., no cardiac modality usable, excessive missingness, or high predictive entropy) → **prediction withheld**.
4. `SYSTEM UNAVAILABLE` — All modalities are unavailable → **sensor/data failure reported**.
