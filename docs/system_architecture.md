# System Architecture

The architecture separates **data ingestion**, **signal processing**, **missingness simulation**, **quality/reliability gating**, **ML experimentation**, and **interactive visualisation**:

```text
[WESAD / BIDMC] -> data_loader.py -> preprocessing.py (time-aligned windows)
                                            │
                                            ▼
                                 missing_modality.py (Scenarios A–F + 6 degradations)
                                    │             │
                                    ▼             ▼
                         signal_quality.py   feature_extraction.py (NaN for missing)
                                    │             │
                                    │             ▼
                                    │          model.py (Baseline / Dropout / LateFusion)
                                    │             │
                                    ▼             ▼
                                 reliability.py + selective_prediction.py
                                            │
                                            ▼
                         [RELIABLE | DEGRADED | INSUFFICIENT (ABSTAIN) | UNAVAILABLE]
                                            │
                                            ▼
                              app.py (7-Page Streamlit Dashboard) + history_db.py (SQLite)
```
