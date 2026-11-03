"""
SQLite persistence for SmartDesk.

Two tables:
  frames  - one row per inference pass (the raw record of what was seen)
  alerts  - one row per decision the system acted on

The alerts table is what the dashboard shows as an audit trail: every alert
carries the detection evidence that produced it, so a user can see why the
system made a call.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    object_count    INTEGER NOT NULL,
    uncertain_count INTEGER NOT NULL DEFAULT 0,
    clutter_level   TEXT    NOT NULL,
    detections      TEXT    NOT NULL,
    inference_ms    REAL
);

CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames (timestamp);

CREATE TABLE IF NOT EXISTS alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT    NOT NULL,
    alert_type   TEXT    NOT NULL,
    severity     TEXT    NOT NULL,
    item         TEXT,
    object_count INTEGER,
    message      TEXT    NOT NULL,
    evidence     TEXT,
    email_sent   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts (timestamp);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False because the camera worker thread and the
        # FastAPI request threads both touch this connection; the lock below
        # serialises them.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ---- writes ------------------------------------------------------

    def record_frame(
        self,
        object_count: int,
        uncertain_count: int,
        clutter_level: str,
        detections: List[Dict[str, Any]],
        inference_ms: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO frames (timestamp, object_count, uncertain_count, "
                "clutter_level, detections, inference_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    utcnow(),
                    object_count,
                    uncertain_count,
                    clutter_level,
                    json.dumps(detections),
                    inference_ms,
                ),
            )
            self._conn.commit()

    def record_alert(
        self,
        alert_type: str,
        severity: str,
        message: str,
        item: Optional[str] = None,
        object_count: Optional[int] = None,
        evidence: Optional[Dict[str, Any]] = None,
        email_sent: bool = False,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO alerts (timestamp, alert_type, severity, item, "
                "object_count, message, evidence, email_sent) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    utcnow(),
                    alert_type,
                    severity,
                    item,
                    object_count,
                    message,
                    json.dumps(evidence or {}),
                    int(email_sent),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def mark_email_sent(self, alert_id: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE alerts SET email_sent = 1 WHERE id = ?", (alert_id,))
            self._conn.commit()

    # ---- reads -------------------------------------------------------

    def recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item["evidence"] or "{}")
            item["email_sent"] = bool(item["email_sent"])
            out.append(item)
        return out

    def stats(self) -> Dict[str, Any]:
        """Summary numbers for the dashboard's statistics panel."""
        with self._lock:
            total_alerts = self._conn.execute("SELECT COUNT(*) AS c FROM alerts").fetchone()["c"]
            total_frames = self._conn.execute("SELECT COUNT(*) AS c FROM frames").fetchone()["c"]
            by_type = self._conn.execute(
                "SELECT alert_type, COUNT(*) AS c FROM alerts GROUP BY alert_type"
            ).fetchall()
            # Average object count over the last hour of frames.
            avg_row = self._conn.execute(
                "SELECT AVG(object_count) AS a FROM frames "
                "WHERE timestamp >= datetime('now', '-1 hour')"
            ).fetchone()
            recent_levels = self._conn.execute(
                "SELECT clutter_level, COUNT(*) AS c FROM frames "
                "WHERE timestamp >= datetime('now', '-1 hour') GROUP BY clutter_level"
            ).fetchall()

        return {
            "total_alerts": total_alerts,
            "total_frames": total_frames,
            "alerts_by_type": {r["alert_type"]: r["c"] for r in by_type},
            "avg_object_count_last_hour": round(avg_row["a"], 2) if avg_row["a"] is not None else None,
            "clutter_levels_last_hour": {r["clutter_level"]: r["c"] for r in recent_levels},
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
