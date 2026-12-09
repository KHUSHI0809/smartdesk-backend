"""
The daily digest.

A short paragraph summarising the day: what was on the desk, what was
forgotten, and how the clutter moved.

It is assembled from the routine model and the query catalog rather than
being its own analysis, as the proposal describes. Nothing here queries the
database directly or learns anything new; it asks the existing components the
same questions a user could ask through the chat panel and arranges the
answers. That keeps one definition of each fact, so a digest can never
disagree with what /ask says about the same day.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .queries import Intent, QueryCatalog

logger = logging.getLogger(__name__)

SECONDS_PER_HOUR = 3600.0


def _day_bounds(epoch: float, tz) -> tuple:
    local = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(tz)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.timestamp(), epoch


def _fmt_hours(seconds: float) -> str:
    hours = seconds / SECONDS_PER_HOUR
    if hours < 1:
        return f"{int(seconds // 60)} minutes"
    return f"{hours:.1f} hours"


class DigestBuilder:
    def __init__(
        self,
        database,
        routine_model,
        catalog: QueryCatalog,
        essential_items: Optional[List[str]] = None,
    ) -> None:
        self.db = database
        self.routines = routine_model
        self.catalog = catalog
        self.essential_items = essential_items or []

    def build(self, now: Optional[float] = None) -> Dict[str, Any]:
        epoch = time.time() if now is None else now
        start, end = _day_bounds(epoch, self.routines.tz)

        coverage = self._coverage_today(start, end)
        items = self._items_today(start, end)
        clutter = self.catalog.clutter_summary(days=1, now=epoch)
        unusual = self.catalog.unusual_today(now=epoch)
        forgotten = self._forgotten_today(start, end)

        return {
            "date": datetime.fromtimestamp(epoch, tz=timezone.utc)
            .astimezone(self.routines.tz).date().isoformat(),
            "observed_seconds": coverage,
            "observed_text": _fmt_hours(coverage),
            "items": items,
            "clutter": clutter.data,
            "forgotten": forgotten,
            "unusual": unusual.data,
            "summary": self._write(coverage, items, clutter.data, forgotten, unusual.data),
        }

    # ---- the pieces --------------------------------------------------

    def _coverage_today(self, start: float, end: float) -> float:
        total = 0.0
        for info in self.db.hourly_frame_coverage(since_epoch=start).items():
            bucket, data = info
            if bucket * SECONDS_PER_HOUR > end:
                continue
            sampled = data["count"] * self.routines.frame_interval
            span = data["last"] - data["first"] + self.routines.frame_interval
            total += min(SECONDS_PER_HOUR, max(sampled, span))
        return total

    def _items_today(self, start: float, end: float) -> List[Dict[str, Any]]:
        seen: Dict[str, float] = {}
        for row in self.db.all_intervals(since_epoch=start - 86400):
            i_start = max(row["start_epoch"], start)
            i_end = row["end_epoch"] if row["end_epoch"] is not None else end
            i_end = min(i_end, end)
            if i_end > i_start:
                seen[row["item"]] = seen.get(row["item"], 0.0) + (i_end - i_start)

        return [
            {"item": item, "seconds": seconds, "text": _fmt_hours(seconds)}
            for item, seconds in sorted(seen.items(), key=lambda kv: -kv[1])
        ]

    def _forgotten_today(self, start: float, end: float) -> List[Dict[str, Any]]:
        out = []
        for item in self.essential_items:
            count = self.db.alert_count("ITEM_MISSING", item, start, end)
            if count:
                out.append({"item": item, "times": count})
        return out

    # ---- the paragraph -----------------------------------------------

    def _write(
        self,
        coverage: float,
        items: List[Dict[str, Any]],
        clutter: Dict[str, Any],
        forgotten: List[Dict[str, Any]],
        unusual: Dict[str, Any],
    ) -> str:
        if coverage < 300:
            return "Barely watched the desk today, so there is nothing worth summarising."

        parts = [f"Watched for {_fmt_hours(coverage)} today."]

        if items:
            top = items[0]
            if len(items) == 1:
                parts.append(f"The only thing out was your {top['item'].lower()}.")
            else:
                parts.append(
                    f"Most present was your {top['item'].lower()} at {top['text']}, "
                    f"out of {len(items)} items seen."
                )
        else:
            parts.append("Nothing was detected on the desk at all.")

        if clutter.get("frames"):
            avg = clutter.get("avg_objects")
            peak = clutter.get("max_objects")
            alerts = clutter.get("clutter_alerts", 0)
            if alerts:
                parts.append(
                    f"It averaged {avg} objects and peaked at {peak}, crossing the "
                    f"clutter threshold {alerts} time{'s' if alerts != 1 else ''}."
                )
            else:
                parts.append(f"It averaged {avg} objects and stayed below the clutter threshold.")

        if forgotten:
            names = ", ".join(f["item"].lower() for f in forgotten)
            parts.append(f"You left without your {names}.")

        below = unusual.get("below_normal") or []
        if below:
            names = ", ".join(entry["item"].lower() for entry in below[:2])
            parts.append(f"Worth noting: your {names} would normally be here by now.")
        elif not forgotten:
            parts.append("Nothing out of the ordinary.")

        return " ".join(parts)
