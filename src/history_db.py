"""SQLite persistence for experiment runs and reliability-aware decision events."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = Path("experiments/results/history.db")


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                event_type TEXT NOT NULL,
                dataset_source TEXT,
                subject_id TEXT,
                missing_config TEXT,
                quality_summary TEXT,
                model_used TEXT,
                outcome TEXT,
                prediction TEXT,
                metrics_json TEXT
            )
            """
        )
        conn.commit()
    return path


def log_event(
    event_type: str,
    dataset_source: str = "",
    subject_id: str = "",
    missing_config: Optional[Dict[str, Any]] = None,
    quality_summary: Optional[Dict[str, Any]] = None,
    model_used: str = "",
    outcome: str = "",
    prediction: str = "",
    metrics: Optional[Dict[str, Any]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    path = init_db(db_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO experiment_history (
                timestamp_utc, event_type, dataset_source, subject_id,
                missing_config, quality_summary, model_used, outcome,
                prediction, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                event_type,
                dataset_source,
                subject_id,
                json.dumps(missing_config or {}),
                json.dumps(quality_summary or {}),
                model_used,
                outcome,
                prediction,
                json.dumps(metrics or {}),
            ),
        )
        conn.commit()


def fetch_history(
    limit: int = 100,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM experiment_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def clear_history(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM experiment_history")
        conn.commit()
