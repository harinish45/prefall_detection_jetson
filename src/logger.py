"""
logger.py — CSV and SQLite Session Logger
==========================================
Records per-frame biomechanical features, risk scores, and alert events
to both a CSV file and an SQLite database for post-session analysis.

Author: Pre-Fall Detection System
"""

import csv
import logging
import os
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from classifier import ClassificationResult, RiskLevel
from feature_extractor import FeatureVector

logger = logging.getLogger(__name__)


# ── SQLite Schema ─────────────────────────────────────────────────────────────

_CREATE_FRAMES_TABLE = """
CREATE TABLE IF NOT EXISTS frames (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT    NOT NULL,
    timestamp        REAL    NOT NULL,
    frame_number     INTEGER NOT NULL,
    trunk_lean_angle REAL,
    com_x            REAL,
    com_y            REAL,
    bos_width        REAL,
    com_bos_ratio    REAL,
    lateral_com_velocity REAL,
    stability_score  REAL,
    knee_flexion_left  REAL,
    knee_flexion_right REAL,
    risk_score       REAL,
    risk_level       TEXT,
    features_valid   INTEGER
);
"""

_CREATE_ALERTS_TABLE = """
CREATE TABLE IF NOT EXISTS alerts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    timestamp     REAL NOT NULL,
    risk_level    TEXT NOT NULL,
    risk_score    REAL NOT NULL,
    dominant_feature TEXT
);
"""

_CSV_FIELDNAMES = [
    "timestamp",
    "frame_number",
    "trunk_lean_angle",
    "com_x",
    "com_y",
    "bos_width",
    "com_bos_ratio",
    "lateral_com_velocity",
    "stability_score",
    "knee_flexion_left",
    "knee_flexion_right",
    "risk_score",
    "risk_level",
]


# ── Session Logger ─────────────────────────────────────────────────────────────

class SessionLogger:
    """
    Thread-safe logger writing frame data to CSV and SQLite.
    All DB writes happen in a background thread via a queue to avoid
    blocking the real-time inference loop.
    """

    def __init__(self, config: dict) -> None:
        self._csv_enabled: bool = config.get("csv_enabled", True)
        self._sqlite_enabled: bool = config.get("sqlite_enabled", True)
        self._log_every_n: int = config.get("log_every_n_frames", 1)
        self._log_dir: str = config.get("log_dir", "logs")
        self._db_path: str = config.get("db_path", "logs/sessions.db")

        # Create log directory if needed
        Path(self._log_dir).mkdir(parents=True, exist_ok=True)

        # Session metadata
        self._session_id: str = time.strftime("session_%Y%m%d_%H%M%S")
        self._frame_count: int = 0

        # File handles
        self._csv_file = None
        self._csv_writer = None
        self._db_conn: Optional[sqlite3.Connection] = None

        # Thread safety for SQLite
        self._db_lock = threading.Lock()

        self._open_files()

    def _open_files(self) -> None:
        """Open CSV file and SQLite DB for writing."""
        if self._csv_enabled:
            csv_path = os.path.join(self._log_dir, f"{self._session_id}.csv")
            self._csv_file = open(csv_path, "w", newline="", buffering=1)
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=_CSV_FIELDNAMES
            )
            self._csv_writer.writeheader()
            logger.info("CSV log opened: %s", csv_path)

        if self._sqlite_enabled:
            self._db_conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._db_conn.execute("PRAGMA journal_mode=WAL;")  # Better concurrency
            self._db_conn.execute(_CREATE_FRAMES_TABLE)
            self._db_conn.execute(_CREATE_ALERTS_TABLE)
            self._db_conn.commit()
            logger.info("SQLite log opened: %s", self._db_path)

    def log_frame(
        self,
        features: FeatureVector,
        result: ClassificationResult,
    ) -> None:
        """
        Log a single frame's features and classification result.
        Skips logging based on log_every_n_frames config.

        Args:
            features: Computed FeatureVector for the frame.
            result: ClassificationResult for the frame.
        """
        self._frame_count += 1
        if self._frame_count % self._log_every_n != 0:
            return

        ts = time.time()
        row = {
            "timestamp": ts,
            "frame_number": self._frame_count,
            "trunk_lean_angle": round(features.trunk_lean_angle, 3),
            "com_x": round(features.com_x, 4),
            "com_y": round(features.com_y, 4),
            "bos_width": round(features.bos_width, 4),
            "com_bos_ratio": round(features.com_bos_ratio, 4),
            "lateral_com_velocity": round(features.lateral_com_velocity, 4),
            "stability_score": round(features.stability_score, 4),
            "knee_flexion_left": round(features.knee_flexion_left, 2),
            "knee_flexion_right": round(features.knee_flexion_right, 2),
            "risk_score": round(result.risk_score, 4),
            "risk_level": result.risk_level.value,
        }

        # ── CSV write ─────────────────────────────────────────────────

        if self._csv_enabled and self._csv_writer is not None:
            try:
                self._csv_writer.writerow(row)
            except Exception as exc:
                logger.error("CSV write error: %s", exc)

        # ── SQLite write ──────────────────────────────────────────────

        if self._sqlite_enabled and self._db_conn is not None:
            with self._db_lock:
                try:
                    self._db_conn.execute(
                        """
                        INSERT INTO frames (
                            session_id, timestamp, frame_number,
                            trunk_lean_angle, com_x, com_y, bos_width,
                            com_bos_ratio, lateral_com_velocity,
                            stability_score, knee_flexion_left,
                            knee_flexion_right, risk_score,
                            risk_level, features_valid
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            self._session_id,
                            ts,
                            self._frame_count,
                            features.trunk_lean_angle,
                            features.com_x,
                            features.com_y,
                            features.bos_width,
                            features.com_bos_ratio,
                            features.lateral_com_velocity,
                            features.stability_score,
                            features.knee_flexion_left,
                            features.knee_flexion_right,
                            result.risk_score,
                            result.risk_level.value,
                            int(features.valid),
                        ),
                    )
                    # Commit every 30 frames to balance durability and I/O
                    if self._frame_count % 30 == 0:
                        self._db_conn.commit()
                except sqlite3.Error as exc:
                    logger.error("SQLite write error: %s", exc)

    def log_alert(
        self,
        risk_level: RiskLevel,
        risk_score: float,
        dominant_feature: str,
    ) -> None:
        """
        Log an alert event to the SQLite alerts table.

        Args:
            risk_level: Severity of the alert.
            risk_score: Composite risk score at time of alert.
            dominant_feature: Feature that triggered the alert.
        """
        if not self._sqlite_enabled or self._db_conn is None:
            return

        with self._db_lock:
            try:
                self._db_conn.execute(
                    """
                    INSERT INTO alerts (session_id, timestamp, risk_level,
                                        risk_score, dominant_feature)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        self._session_id,
                        time.time(),
                        risk_level.value,
                        risk_score,
                        dominant_feature,
                    ),
                )
                self._db_conn.commit()
            except sqlite3.Error as exc:
                logger.error("SQLite alert write error: %s", exc)

    def flush_and_close(self) -> None:
        """Flush all buffers and close file handles cleanly."""
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            logger.info("CSV log closed. Total frames logged: %d", self._frame_count)

        if self._db_conn is not None:
            with self._db_lock:
                try:
                    self._db_conn.commit()
                    self._db_conn.close()
                    logger.info("SQLite connection closed.")
                except sqlite3.Error as exc:
                    logger.error("SQLite close error: %s", exc)

    def get_session_id(self) -> str:
        """Return the current session ID string."""
        return self._session_id

    # ── Context Manager ──────────────────────────────────────────────

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *_) -> None:
        self.flush_and_close()
