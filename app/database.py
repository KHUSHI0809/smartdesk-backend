"""
SQLite persistence for SmartDesk.

Project 1 tables:
  frames    - one row per inference pass (the raw record of what was seen)
  alerts    - one row per decision the system acted on

Project 2 tables:
  item_presence_intervals - one row per continuous stretch an item was on the
      desk. Writing one row per detection per frame would be millions of rows
      a day; an interval is one row per stretch and answers recall questions
      ("when did I last have my keys") directly.
  anomaly_events - routine deviations raised by the learned model, kept apart
      from the threshold alerts so the two kinds of decision stay separable.

A note on time. Project 1 stored timestamps as ISO strings and compared them
against SQLite's datetime('now'), which formats with a space instead of a T
and no offset. Those comparisons happened to work for same-day queries and
would have failed subtly elsewhere. Every table now also carries an `epoch`
column of UTC seconds as a REAL, and all new time arithmetic uses it. The ISO
column stays for display and for the existing endpoints.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

CREATE TABLE IF NOT EXISTS item_presence_intervals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    item        TEXT    NOT NULL,
    start_epoch REAL    NOT NULL,
    end_epoch   REAL,              -- NULL while the item is still on the desk
    mean_conf   REAL,
    samples     INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_intervals_item  ON item_presence_intervals (item);
CREATE INDEX IF NOT EXISTS idx_intervals_start ON item_presence_intervals (start_epoch);
CREATE INDEX IF NOT EXISTS idx_intervals_open  ON item_presence_intervals (end_epoch)
    WHERE end_epoch IS NULL;

CREATE TABLE IF NOT EXISTS anomaly_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    epoch       REAL    NOT NULL,
    item        TEXT    NOT NULL,
    hour        INTEGER NOT NULL,
    expected    REAL    NOT NULL,   -- learned presence probability for that hour
    samples     INTEGER NOT NULL,   -- observations the probability rests on
    message     TEXT    NOT NULL,
    evidence    TEXT
);

CREATE INDEX IF NOT EXISTS idx_anomalies_epoch ON anomaly_events (epoch);
CREATE INDEX IF NOT EXISTS idx_anomalies_item  ON anomaly_events (item);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")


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
            self._migrate()
            self._conn.commit()

    # ---- migration ---------------------------------------------------

    def _migrate(self) -> None:
        """
        Add the epoch column to an existing Project 1 frames table and
        backfill it. Safe to run on every startup.
        """
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(frames)")}
        if "epoch" not in cols:
            self._conn.execute("ALTER TABLE frames ADD COLUMN epoch REAL")
            # strftime('%s', ...) parses the ISO strings Project 1 wrote.
            self._conn.execute(
                "UPDATE frames SET epoch = CAST(strftime('%s', timestamp) AS REAL) "
                "WHERE epoch IS NULL"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_frames_epoch ON frames (epoch)"
            )

        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(alerts)")}
        if "epoch" not in cols:
            self._conn.execute("ALTER TABLE alerts ADD COLUMN epoch REAL")
            self._conn.execute(
                "UPDATE alerts SET epoch = CAST(strftime('%s', timestamp) AS REAL) "
                "WHERE epoch IS NULL"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_epoch ON alerts (epoch)"
            )

    # ---- writes: frames and alerts -----------------------------------

    def record_frame(
        self,
        object_count: int,
        uncertain_count: int,
        clutter_level: str,
        detections: List[Dict[str, Any]],
        inference_ms: Optional[float] = None,
        epoch: Optional[float] = None,
    ) -> None:
        now = time.time() if epoch is None else epoch
        with self._lock:
            self._conn.execute(
                "INSERT INTO frames (timestamp, epoch, object_count, uncertain_count, "
                "clutter_level, detections, inference_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    iso(now),
                    now,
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
        epoch: Optional[float] = None,
    ) -> int:
        now = time.time() if epoch is None else epoch
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO alerts (timestamp, epoch, alert_type, severity, item, "
                "object_count, message, evidence, email_sent) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iso(now),
                    now,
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

    # ---- writes: presence intervals ----------------------------------

    def open_interval(self, item: str, start_epoch: float, mean_conf: float = 0.0) -> int:
        """Start an interval. end_epoch stays NULL until the item leaves."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO item_presence_intervals (item, start_epoch, mean_conf, samples) "
                "VALUES (?, ?, ?, 1)",
                (item, start_epoch, mean_conf),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def touch_interval(self, interval_id: int, mean_conf: float) -> None:
        """Running mean of confidence while an interval is open."""
        with self._lock:
            self._conn.execute(
                "UPDATE item_presence_intervals "
                "SET mean_conf = ((mean_conf * samples) + ?) / (samples + 1), "
                "    samples = samples + 1 "
                "WHERE id = ?",
                (mean_conf, interval_id),
            )
            self._conn.commit()

    def close_interval(self, interval_id: int, end_epoch: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE item_presence_intervals SET end_epoch = ? WHERE id = ?",
                (end_epoch, interval_id),
            )
            self._conn.commit()

    def close_dangling_intervals(self) -> int:
        """
        Close intervals left open by a crash or an unclean shutdown, using the
        last frame we actually recorded as the end. Called on startup so a
        power cut does not leave an item looking permanently present.
        """
        with self._lock:
            row = self._conn.execute("SELECT MAX(epoch) AS e FROM frames").fetchone()
            last_frame = row["e"]
            if last_frame is None:
                return 0
            cur = self._conn.execute(
                "UPDATE item_presence_intervals SET end_epoch = ? "
                "WHERE end_epoch IS NULL AND start_epoch <= ?",
                (last_frame, last_frame),
            )
            self._conn.commit()
            return cur.rowcount

    # ---- writes: anomalies -------------------------------------------

    def record_anomaly(
        self,
        item: str,
        hour: int,
        expected: float,
        samples: int,
        message: str,
        evidence: Optional[Dict[str, Any]] = None,
        epoch: Optional[float] = None,
    ) -> int:
        now = time.time() if epoch is None else epoch
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO anomaly_events (timestamp, epoch, item, hour, expected, "
                "samples, message, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (iso(now), now, item, hour, expected, samples, message,
                 json.dumps(evidence or {})),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def last_anomaly_epoch(self, item: str) -> Optional[float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(epoch) AS e FROM anomaly_events WHERE item = ?", (item,)
            ).fetchone()
        return row["e"]

    def recent_anomalies(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM anomaly_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            rec = dict(row)
            rec["evidence"] = json.loads(rec["evidence"] or "{}")
            out.append(rec)
        return out

    # ---- reads: intervals --------------------------------------------

    def all_intervals(self, since_epoch: Optional[float] = None) -> List[Dict[str, Any]]:
        """Every interval, open ones included (end_epoch None)."""
        sql = "SELECT item, start_epoch, end_epoch, mean_conf FROM item_presence_intervals"
        params: Tuple[Any, ...] = ()
        if since_epoch is not None:
            sql += " WHERE start_epoch >= ?"
            params = (since_epoch,)
        sql += " ORDER BY start_epoch"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def intervals_for_item(
        self, item: str, since_epoch: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        sql = ("SELECT start_epoch, end_epoch, mean_conf FROM item_presence_intervals "
               "WHERE item = ?")
        params: List[Any] = [item]
        if since_epoch is not None:
            sql += " AND (end_epoch IS NULL OR end_epoch >= ?)"
            params.append(since_epoch)
        sql += " ORDER BY start_epoch"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def last_seen(self, item: str) -> Optional[Dict[str, Any]]:
        """Most recent interval for an item, whether open or closed."""
        with self._lock:
            row = self._conn.execute(
                "SELECT start_epoch, end_epoch, mean_conf FROM item_presence_intervals "
                "WHERE item = ? ORDER BY start_epoch DESC LIMIT 1",
                (item,),
            ).fetchone()
        return dict(row) if row else None

    def known_items(self) -> List[str]:
        """Items the system has actually observed, not the full class list."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT item FROM item_presence_intervals ORDER BY item"
            ).fetchall()
        return [r["item"] for r in rows]

    # ---- reads: coverage ---------------------------------------------

    def frame_epochs(self, since_epoch: Optional[float] = None) -> List[float]:
        """
        Timestamps of every recorded frame. The routine model uses these to
        work out which hours were actually observed: an hour the Jetson spent
        switched off is missing data, not an empty desk, and conflating the
        two would teach the model that the desk is bare whenever it is
        unplugged.
        """
        sql = "SELECT epoch FROM frames WHERE epoch IS NOT NULL"
        params: Tuple[Any, ...] = ()
        if since_epoch is not None:
            sql += " AND epoch >= ?"
            params = (since_epoch,)
        sql += " ORDER BY epoch"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [r["epoch"] for r in rows]

    def hourly_frame_coverage(
        self, since_epoch: Optional[float] = None
    ) -> Dict[int, Dict[str, float]]:
        """
        Per hour bucket (epoch // 3600, so a specific hour on a specific
        date): how many frames, and the first and last of them.

        Both the count and the span are needed. The count says whether the
        system sampled enough of that hour to say anything; the span says how
        much of the hour those samples actually cover. Using the count alone
        breaks whenever the real capture cadence differs from the configured
        one, which makes a sparsely sampled hour look like a brief one.

        Aggregating in SQL rather than pulling every timestamp matters: at
        five frames a second, a fortnight of running is several million rows.
        """
        sql = ("SELECT CAST(epoch / 3600 AS INTEGER) AS bucket, COUNT(*) AS n, "
               "MIN(epoch) AS first, MAX(epoch) AS last "
               "FROM frames WHERE epoch IS NOT NULL")
        params: Tuple[Any, ...] = ()
        if since_epoch is not None:
            sql += " AND epoch >= ?"
            params = (since_epoch,)
        sql += " GROUP BY bucket"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return {
            int(r["bucket"]): {
                "count": int(r["n"]),
                "first": float(r["first"]),
                "last": float(r["last"]),
            }
            for r in rows
        }

    def coverage_summary(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT MIN(epoch) AS first, MAX(epoch) AS last, COUNT(*) AS n "
                "FROM frames WHERE epoch IS NOT NULL"
            ).fetchone()
        return {
            "first_frame": row["first"],
            "last_frame": row["last"],
            "total_frames": row["n"],
        }

    # ---- reads: clutter ----------------------------------------------

    def clutter_between(self, start_epoch: float, end_epoch: float) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, AVG(object_count) AS avg_n, MAX(object_count) AS max_n "
                "FROM frames WHERE epoch BETWEEN ? AND ?",
                (start_epoch, end_epoch),
            ).fetchone()
            levels = self._conn.execute(
                "SELECT clutter_level, COUNT(*) AS c FROM frames "
                "WHERE epoch BETWEEN ? AND ? GROUP BY clutter_level",
                (start_epoch, end_epoch),
            ).fetchall()
        return {
            "frames": row["n"],
            "avg_objects": round(row["avg_n"], 2) if row["avg_n"] is not None else None,
            "max_objects": row["max_n"],
            "levels": {r["clutter_level"]: r["c"] for r in levels},
        }

    def alert_count(
        self, alert_type: str, item: Optional[str], start_epoch: float, end_epoch: float
    ) -> int:
        sql = ("SELECT COUNT(*) AS c FROM alerts WHERE alert_type = ? "
               "AND epoch BETWEEN ? AND ?")
        params: List[Any] = [alert_type, start_epoch, end_epoch]
        if item is not None:
            sql += " AND item = ?"
            params.append(item)
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return int(row["c"])

    # ---- reads: alerts and stats (Project 1) -------------------------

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
        hour_ago = time.time() - 3600
        with self._lock:
            total_alerts = self._conn.execute("SELECT COUNT(*) AS c FROM alerts").fetchone()["c"]
            total_frames = self._conn.execute("SELECT COUNT(*) AS c FROM frames").fetchone()["c"]
            total_anoms = self._conn.execute(
                "SELECT COUNT(*) AS c FROM anomaly_events"
            ).fetchone()["c"]
            by_type = self._conn.execute(
                "SELECT alert_type, COUNT(*) AS c FROM alerts GROUP BY alert_type"
            ).fetchall()
            avg_row = self._conn.execute(
                "SELECT AVG(object_count) AS a FROM frames WHERE epoch >= ?", (hour_ago,)
            ).fetchone()
            recent_levels = self._conn.execute(
                "SELECT clutter_level, COUNT(*) AS c FROM frames WHERE epoch >= ? "
                "GROUP BY clutter_level", (hour_ago,)
            ).fetchall()
            intervals = self._conn.execute(
                "SELECT COUNT(*) AS c FROM item_presence_intervals"
            ).fetchone()["c"]

        return {
            "total_alerts": total_alerts,
            "total_frames": total_frames,
            "total_anomalies": total_anoms,
            "total_intervals": intervals,
            "alerts_by_type": {r["alert_type"]: r["c"] for r in by_type},
            "avg_object_count_last_hour": round(avg_row["a"], 2) if avg_row["a"] is not None else None,
            "clutter_levels_last_hour": {r["clutter_level"]: r["c"] for r in recent_levels},
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
