"""
The query catalog.

Five parameterized queries, and nothing else that answers a user question
touches the database. The language model picks which one to run and supplies
the arguments; it never writes SQL. That boundary is the whole safety story
for this feature: a confused model produces a wrong-but-valid query choice,
not a broken statement or a dropped table.

Every result carries the evidence it was computed from, so the dashboard can
show the rows behind an answer rather than asking the user to trust it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class Intent(str, Enum):
    LAST_SEEN = "last_seen"
    PRESENCE_OVER_PERIOD = "presence_over_period"
    MISSING_FREQUENCY = "missing_frequency"
    CLUTTER_SUMMARY = "clutter_summary"
    UNUSUAL_TODAY = "unusual_today"


#: Intents that need an item name to mean anything.
NEEDS_ITEM = {Intent.LAST_SEEN, Intent.PRESENCE_OVER_PERIOD, Intent.MISSING_FREQUENCY}

INTENT_EXAMPLES = {
    Intent.LAST_SEEN: "When did I last have my keys?",
    Intent.PRESENCE_OVER_PERIOD: "Was my wallet on the desk yesterday?",
    Intent.MISSING_FREQUENCY: "How often do I forget my phone?",
    Intent.CLUTTER_SUMMARY: "How cluttered was my desk this week?",
    Intent.UNUSUAL_TODAY: "Is anything unusual today?",
}


@dataclass
class QueryResult:
    intent: Intent
    item: Optional[str]
    period_days: Optional[int]
    found: bool
    data: Dict[str, Any] = field(default_factory=dict)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.value,
            "item": self.item,
            "period_days": self.period_days,
            "found": self.found,
            "data": self.data,
            "evidence": self.evidence,
            "note": self.note,
        }


def _period_bounds(days: int, now: Optional[float] = None) -> tuple:
    end = time.time() if now is None else now
    return end - days * 86400, end


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} seconds"
    if seconds < 3600:
        return f"{seconds // 60} minutes"
    hours, rem = divmod(seconds, 3600)
    minutes = rem // 60
    if hours < 24:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


class QueryCatalog:
    def __init__(self, database, routine_model) -> None:
        self.db = database
        self.routines = routine_model

    # ---- dispatch ----------------------------------------------------

    def run(
        self,
        intent: Intent,
        item: Optional[str] = None,
        period_days: Optional[int] = None,
        now: Optional[float] = None,
    ) -> QueryResult:
        if intent in NEEDS_ITEM and not item:
            return QueryResult(
                intent=intent, item=None, period_days=period_days, found=False,
                note="That question needs an item name.",
            )

        if intent is Intent.LAST_SEEN:
            return self.last_seen(item, now)
        if intent is Intent.PRESENCE_OVER_PERIOD:
            return self.presence_over_period(item, period_days or 1, now)
        if intent is Intent.MISSING_FREQUENCY:
            return self.missing_frequency(item, period_days or 7, now)
        if intent is Intent.CLUTTER_SUMMARY:
            return self.clutter_summary(period_days or 7, now)
        return self.unusual_today(now)

    # ---- the five ----------------------------------------------------

    def last_seen(self, item: str, now: Optional[float] = None) -> QueryResult:
        epoch = time.time() if now is None else now
        row = self.db.last_seen(item)

        if row is None:
            return QueryResult(
                intent=Intent.LAST_SEEN, item=item, period_days=None, found=False,
                note=f"{item} has never been detected on the desk.",
            )

        still_there = row["end_epoch"] is None
        end = epoch if still_there else row["end_epoch"]
        return QueryResult(
            intent=Intent.LAST_SEEN,
            item=item,
            period_days=None,
            found=True,
            data={
                "still_present": still_there,
                "start_epoch": row["start_epoch"],
                "end_epoch": row["end_epoch"],
                "ago_seconds": max(0.0, epoch - end),
                "ago_text": _fmt_duration(epoch - end),
                "duration_text": _fmt_duration(end - row["start_epoch"]),
                "mean_confidence": round(row["mean_conf"] or 0.0, 3),
            },
            evidence=[dict(row)],
        )

    def presence_over_period(
        self, item: str, days: int, now: Optional[float] = None
    ) -> QueryResult:
        start, end = _period_bounds(days, now)
        rows = self.db.intervals_for_item(item, since_epoch=start)

        total = 0.0
        clipped: List[Dict[str, Any]] = []
        for row in rows:
            i_start = max(row["start_epoch"], start)
            i_end = row["end_epoch"] if row["end_epoch"] is not None else end
            i_end = min(i_end, end)
            if i_end > i_start:
                total += i_end - i_start
                clipped.append({
                    "start_epoch": i_start,
                    "end_epoch": i_end,
                    "seconds": i_end - i_start,
                })

        # Compare against observed time, not wall-clock time, so a period when
        # the system was switched off does not read as the item being away.
        observed = 0.0
        for info in self.db.hourly_frame_coverage(since_epoch=start).values():
            sampled = info["count"] * self.routines.frame_interval
            span = info["last"] - info["first"] + self.routines.frame_interval
            observed += min(3600.0, max(sampled, span))

        return QueryResult(
            intent=Intent.PRESENCE_OVER_PERIOD,
            item=item,
            period_days=days,
            found=bool(clipped),
            data={
                "present_seconds": total,
                "present_text": _fmt_duration(total),
                "observed_seconds": observed,
                "observed_text": _fmt_duration(observed),
                "share_of_observed": round(total / observed, 3) if observed else None,
                "appearances": len(clipped),
            },
            evidence=clipped[-10:],
        )

    def missing_frequency(
        self, item: str, days: int, now: Optional[float] = None
    ) -> QueryResult:
        start, end = _period_bounds(days, now)
        count = self.db.alert_count("ITEM_MISSING", item, start, end)
        anomalies = [
            a for a in self.db.recent_anomalies(limit=200)
            if a["item"] == item and start <= a["epoch"] <= end
        ]
        return QueryResult(
            intent=Intent.MISSING_FREQUENCY,
            item=item,
            period_days=days,
            found=True,
            data={
                "alert_count": count,
                "anomaly_count": len(anomalies),
                "per_week": round(count * 7 / days, 2) if days else None,
            },
            evidence=anomalies[:10],
        )

    def clutter_summary(self, days: int, now: Optional[float] = None) -> QueryResult:
        start, end = _period_bounds(days, now)
        summary = self.db.clutter_between(start, end)
        clutter_alerts = self.db.alert_count("CLUTTER", None, start, end)

        return QueryResult(
            intent=Intent.CLUTTER_SUMMARY,
            item=None,
            period_days=days,
            found=summary["frames"] > 0,
            data={**summary, "clutter_alerts": clutter_alerts},
            evidence=[],
        )

    def unusual_today(self, now: Optional[float] = None) -> QueryResult:
        epoch = time.time() if now is None else now
        midnight = (
            datetime.fromtimestamp(epoch, tz=timezone.utc)
            .astimezone(self.routines.tz)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
        )
        anomalies = [
            a for a in self.db.recent_anomalies(limit=100) if a["epoch"] >= midnight
        ]

        # Also report items whose presence today is well below their learned
        # norm for the current hour, even where no alert has fired yet.
        hour = self.routines.local_hour_now(epoch)
        below: List[Dict[str, Any]] = []
        for item in self.routines.items():
            pattern = self.routines.pattern(item, hour)
            if pattern is None or not pattern.reliable or pattern.probability < 0.5:
                continue
            today = self.routines.today_fractions(item, epoch)
            observed = today.get(hour, 0.0)
            if observed < pattern.probability * 0.5:
                below.append({
                    "item": item,
                    "expected": round(pattern.probability, 2),
                    "observed_today": round(observed, 2),
                    "samples": pattern.samples,
                })

        return QueryResult(
            intent=Intent.UNUSUAL_TODAY,
            item=None,
            period_days=None,
            found=bool(anomalies or below),
            data={
                "hour": hour,
                "anomaly_count": len(anomalies),
                "below_normal": below,
            },
            evidence=anomalies[:10],
            note=None if (anomalies or below) else "Nothing out of the ordinary so far today.",
        )
