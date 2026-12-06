"""
The routine model.

Learns, for each item, how likely it is to be on the desk in each hour of the
day, from the system's own observation history.

Three things this gets right that a naive version would not:

  Downtime is not absence. If the Jetson spent an hour switched off, that hour
  is missing data, not an empty desk. Counting it as absence would teach the
  model that the desk is bare whenever it is unplugged. Coverage is derived
  from the frame log, and an hour with too little coverage is excluded from
  both numerator and denominator.

  Local time, not UTC. "My laptop is normally here by 9am" means 9am where the
  user is. The container usually runs in UTC, so the hour-of-day bucketing
  converts explicitly through a configured timezone.

  Pooled across days, not per weekday. Keying on (item, weekday, hour) sounds
  better but is not supportable: a month of logging gives four observations per
  weekday-hour cell. Pooling across all days gives roughly thirty per hour
  bucket in the same period, which is enough to say something defensible. The
  per-weekday split is noted as future work in the proposal.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SECONDS_PER_HOUR = 3600.0


def _zone(name: str):
    """Resolve a timezone name, falling back to UTC rather than crashing."""
    if not name:
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 - a bad TZ name must not take the service down
        logger.warning("Unknown timezone %r, falling back to UTC", name)
        return timezone.utc


@dataclass
class HourPattern:
    item: str
    hour: int                 # local hour of day, 0-23
    probability: float        # fraction of observed days the item was present
    samples: int              # observed day-hours this rests on
    mean_fraction: float      # mean share of the hour the item was present
    reliable: bool            # samples >= the configured minimum

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RoutineModel:
    """
    Built on demand and cached. There is no scheduler: a stale cache is
    rebuilt the next time something asks for it, which removes a background
    job and one more thing that can fail unattended.
    """

    def __init__(
        self,
        database,
        timezone_name: str = "UTC",
        frame_interval: float = 0.2,
        min_coverage_seconds: float = 600.0,
        presence_fraction: float = 0.5,
        min_samples: int = 5,
        cache_seconds: float = 900.0,
    ) -> None:
        self.db = database
        self.timezone_name = timezone_name
        self.tz = _zone(timezone_name)
        self.frame_interval = frame_interval
        self.min_coverage_seconds = min_coverage_seconds
        self.presence_fraction = presence_fraction
        self.min_samples = min_samples
        self.cache_seconds = cache_seconds

        self._lock = threading.Lock()
        self._patterns: Dict[str, Dict[int, HourPattern]] = {}
        self._built_at: Optional[float] = None
        self._coverage: Dict[str, Any] = {}

    # ---- cache -------------------------------------------------------

    @property
    def is_stale(self) -> bool:
        return (
            self._built_at is None
            or (time.time() - self._built_at) > self.cache_seconds
        )

    def ensure_fresh(self) -> None:
        if self.is_stale:
            self.build()

    # ---- building ----------------------------------------------------

    def build(self) -> None:
        """Recompute from the database. Safe to call often; takes a lock."""
        started = time.time()
        with self._lock:
            buckets = self._observed_buckets()
            if not buckets:
                self._patterns = {}
                self._coverage = {
                    "observed_hours": 0,
                    "observed_days": 0,
                    "first_frame": None,
                    "last_frame": None,
                    "timezone": self.timezone_name,
                }
                self._built_at = time.time()
                logger.info("Routine model built with no observed hours")
                return

            presence = self._presence_seconds(set(buckets))
            self._patterns = self._aggregate(buckets, presence)
            self._coverage = self._coverage_summary(buckets)
            self._built_at = time.time()

        logger.info(
            "Routine model built: %d items, %d observed hours, %.2fs",
            len(self._patterns), self._coverage.get("observed_hours", 0),
            time.time() - started,
        )

    def _observed_buckets(self) -> Dict[int, float]:
        """
        Map of hour-bucket index to seconds actually observed in it.

        Two numbers per bucket, used for different things:

          sampled = count * frame_interval, how much time the frames
          themselves account for. This is the gate: an hour with only a
          handful of frames is thrown away whatever span they cover, since
          two frames an hour apart tell you nothing about the hour.

          span = last - first, how much of the hour those frames are spread
          across. This is the denominator, because an item present for ten
          minutes of an hour that was sampled throughout was present for a
          sixth of it, no matter how often the camera fired.

        Taking the larger of the two keeps dense continuous capture (where
        they agree) and sparse-but-spread capture (where the span is right)
        both correct.
        """
        coverage = self.db.hourly_frame_coverage()
        out: Dict[int, float] = {}
        for bucket, info in coverage.items():
            sampled = info["count"] * self.frame_interval
            if sampled < self.min_coverage_seconds:
                continue
            span = info["last"] - info["first"] + self.frame_interval
            out[bucket] = min(SECONDS_PER_HOUR, max(sampled, span))
        return out

    def _presence_seconds(self, buckets: set) -> Dict[str, Dict[int, float]]:
        """For each item, seconds present within each observed hour bucket."""
        now = time.time()
        presence: Dict[str, Dict[int, float]] = {}

        for row in self.db.all_intervals():
            item = row["item"]
            start = row["start_epoch"]
            end = row["end_epoch"] if row["end_epoch"] is not None else now
            if end <= start:
                continue

            per_item = presence.setdefault(item, {})
            first = int(start // SECONDS_PER_HOUR)
            last = int(end // SECONDS_PER_HOUR)
            for bucket in range(first, last + 1):
                if bucket not in buckets:
                    continue
                b_start = bucket * SECONDS_PER_HOUR
                b_end = b_start + SECONDS_PER_HOUR
                overlap = min(end, b_end) - max(start, b_start)
                if overlap > 0:
                    per_item[bucket] = per_item.get(bucket, 0.0) + overlap

        return presence

    def _local_hour(self, bucket: int) -> int:
        dt = datetime.fromtimestamp(bucket * SECONDS_PER_HOUR, tz=timezone.utc)
        return dt.astimezone(self.tz).hour

    def _aggregate(
        self, buckets: Dict[int, float], presence: Dict[str, Dict[int, float]]
    ) -> Dict[str, Dict[int, HourPattern]]:
        """Collapse dated hour buckets into an hour-of-day profile per item."""
        hour_of = {b: self._local_hour(b) for b in buckets}

        patterns: Dict[str, Dict[int, HourPattern]] = {}
        for item, per_bucket in presence.items():
            # tally[hour] = [observed count, present count, fraction sum]
            tally: Dict[int, List[float]] = {h: [0, 0, 0.0] for h in range(24)}

            for bucket, observed_seconds in buckets.items():
                hour = hour_of[bucket]
                seconds = per_bucket.get(bucket, 0.0)
                fraction = min(1.0, seconds / observed_seconds) if observed_seconds else 0.0
                tally[hour][0] += 1
                tally[hour][2] += fraction
                if fraction >= self.presence_fraction:
                    tally[hour][1] += 1

            by_hour: Dict[int, HourPattern] = {}
            for hour, (observed, present, frac_sum) in tally.items():
                if observed == 0:
                    continue
                by_hour[hour] = HourPattern(
                    item=item,
                    hour=hour,
                    probability=present / observed,
                    samples=int(observed),
                    mean_fraction=frac_sum / observed,
                    reliable=observed >= self.min_samples,
                )
            patterns[item] = by_hour

        return patterns

    def _coverage_summary(self, buckets: Dict[int, float]) -> Dict[str, Any]:
        raw = self.db.coverage_summary()
        days = {
            datetime.fromtimestamp(b * SECONDS_PER_HOUR, tz=timezone.utc)
            .astimezone(self.tz).date()
            for b in buckets
        }
        return {
            "observed_hours": len(buckets),
            "observed_days": len(days),
            "first_frame": raw["first_frame"],
            "last_frame": raw["last_frame"],
            "total_frames": raw["total_frames"],
            "timezone": self.timezone_name,
            "min_samples_required": self.min_samples,
        }

    # ---- reading -----------------------------------------------------

    def pattern(self, item: str, hour: int) -> Optional[HourPattern]:
        self.ensure_fresh()
        return self._patterns.get(item, {}).get(hour)

    def for_item(self, item: str) -> List[HourPattern]:
        self.ensure_fresh()
        by_hour = self._patterns.get(item, {})
        return [by_hour[h] for h in sorted(by_hour)]

    def items(self) -> List[str]:
        self.ensure_fresh()
        return sorted(self._patterns)

    def coverage(self) -> Dict[str, Any]:
        self.ensure_fresh()
        return dict(self._coverage)

    def local_hour_now(self, now: Optional[float] = None) -> int:
        epoch = time.time() if now is None else now
        return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(self.tz).hour

    def today_fractions(self, item: str, now: Optional[float] = None) -> Dict[int, float]:
        """
        How much of each hour so far today the item was present, for drawing
        today over the learned baseline.
        """
        epoch = time.time() if now is None else now
        local = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(self.tz)
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        start = midnight.timestamp()

        out: Dict[int, float] = {}
        for row in self.db.intervals_for_item(item, since_epoch=start):
            i_start = max(row["start_epoch"], start)
            i_end = row["end_epoch"] if row["end_epoch"] is not None else epoch
            if i_end <= i_start:
                continue
            first = int(i_start // SECONDS_PER_HOUR)
            last = int(i_end // SECONDS_PER_HOUR)
            for bucket in range(first, last + 1):
                b_start = bucket * SECONDS_PER_HOUR
                b_end = b_start + SECONDS_PER_HOUR
                overlap = min(i_end, b_end) - max(i_start, b_start)
                if overlap > 0:
                    hour = self._local_hour(bucket)
                    out[hour] = min(1.0, out.get(hour, 0.0) + overlap / SECONDS_PER_HOUR)
        return out

    def summary(self) -> Dict[str, Any]:
        self.ensure_fresh()
        return {
            "built_at": self._built_at,
            "stale": self.is_stale,
            "coverage": dict(self._coverage),
            "items": {
                item: [p.to_dict() for p in self.for_item(item)]
                for item in sorted(self._patterns)
            },
        }
