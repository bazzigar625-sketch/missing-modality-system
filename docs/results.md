# Experimental Results & Verification Status

## 1. Automated Verification Suite
All 12 unit and integration tests in `tests/` were executed via `py -m pytest -v` and passed:
- `tests/test_preprocessing.py`: Valid signal filtering, NaN/Inf handling, invalid sampling rate rejection, multi-rate synchronised windowing, and train-only normalisation.
- `tests/test_missing_modality.py`: All Scenarios A–F presets, all 6 degradation modes, and non-mutation of original windows.
- `tests/test_signal_quality.py`: Clean (`GOOD`), noisy/partially missing (`DEGRADED`), and flatline/absent (`UNAVAILABLE`) classification.
- `tests/test_reliability.py`: Four-tier reliability outcomes, separation of model confidence from signal quality, and missing-modality resilience across all three ML models.

## 2. Dataset Benchmark Results
No fabricated numbers are reported. To generate subject-independent WESAD benchmark metrics:
1. Place WESAD subject folders (`S2`–`S17`) in `data/raw/WESAD/`.
2. Open Page 5 (**Model Experiments**) in the Streamlit dashboard and run the LOSO / GroupKFold benchmark.
3. Actual metrics and confusion matrices are saved to `experiments/results/benchmark_results.json` and logged to `experiments/results/history.db`.
