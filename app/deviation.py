"""
Decision 1: routine deviation.

Project 1's rules were configured. You picked a number, and the system fired
when the count crossed it. This one is learned: the threshold comes from the
user's own history, so the same code behaves differently on different desks
without anyone tuning it.

An alert is raised only when all of these hold:

  * the item is normally present in this hour, above `min_probability`
  * that probability rests on at least `min_samples` observed day-hours
  * the current hour has enough coverage to say anything at all
  * the item has not been seen at any point in the current hour
  * nothing was raised for this item within the cooldown

The last three conditions are what stop it crying wolf. Without coverage
checks, every reboot would fire every alert at once; without the cooldown,
one genuine absence would fire every time the check ran.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

SECONDS_PER_HOUR = 3600.0


@dataclass
class Deviation:
    item: str
    hour: int
    expected: float
    samples: int
    observed_fraction: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item": self.item,
            "hour": self.hour,
            "expected": round(self.expected, 3),
            "samples": self.samples,
            "observed_fraction": round(self.observed_fraction, 3),
            "message": self.message,
        }


class DeviationDetector:
    def __init__(
        self,
        database,
        routine_model,
        min_probability: float = 0.7,
        min_samples: int = 5,
        cooldown_seconds: float = 3 * 3600.0,
        min_hour_coverage: float = 600.0,
        check_interval: float = 300.0,
    ) -> None:
        self.db = database
        self.routines = routine_model
        self.min_probability = min_probability
        self.min_samples = min_samples
        self.cooldown_seconds = cooldown_seconds
        self.min_hour_coverage = min_hour_coverage
        self.check_interval = check_interval
        self._last_check: Optional[float] = None

    # ---- scheduling without a scheduler ------------------------------

    def due(self, now: Optional[float] = None) -> bool:
        epoch = time.time() if now is None else now
        return (
            self._last_check is None
            or (epoch - self._last_check) >= self.check_interval
        )

    def maybe_check(
        self, items: Sequence[str], now: Optional[float] = None
    ) -> List[Deviation]:
        """Called from the pipeline each frame; does real work rarely."""
        epoch = time.time() if now is None else now
        if not self.due(epoch):
            return []
        self._last_check = epoch
        return self.check(items, epoch)

    # ---- the decision ------------------------------------------------

    def check(
        self, items: Sequence[str], now: Optional[float] = None
    ) -> List[Deviation]:
        epoch = time.time() if now is None else now
        hour = self.routines.local_hour_now(epoch)

        if not self._hour_has_coverage(epoch):
            logger.debug("Skipping deviation check: not enough coverage this hour")
            return []

        found: List[Deviation] = []
        for item in items:
            deviation = self._check_item(item, hour, epoch)
            if deviation is not None:
                found.append(deviation)
        return found

    def _hour_has_coverage(self, epoch: float) -> bool:
        """
        Has the system actually been watching this hour? Without this, the
        first minute after a reboot looks exactly like an empty desk.
        """
        bucket = int(epoch // SECONDS_PER_HOUR)
        coverage = self.db.hourly_frame_coverage(since_epoch=bucket * SECONDS_PER_HOUR)
        info = coverage.get(bucket)
        if info is None:
            return False
        sampled = info["count"] * self.routines.frame_interval
        return sampled >= self.min_hour_coverage

    def _check_item(self, item: str, hour: int, epoch: float) -> Optional[Deviation]:
        pattern = self.routines.pattern(item, hour)
        if pattern is None:
            return None
        if pattern.samples < self.min_samples:
            return None
        if pattern.probability < self.min_probability:
            return None

        observed = self.routines.today_fractions(item, epoch).get(hour, 0.0)
        if observed > 0:
            return None  # seen at some point this hour, so not missing

        last = self.db.last_anomaly_epoch(item)
        if last is not None and (epoch - last) < self.cooldown_seconds:
            return None

        message = (
            f"{item} is normally on your desk around this time "
            f"({round(pattern.probability * 100)}% of days observed at "
            f"{hour:02d}:00) but hasn't appeared this hour."
        )
        deviation = Deviation(
            item=item,
            hour=hour,
            expected=pattern.probability,
            samples=pattern.samples,
            observed_fraction=observed,
            message=message,
        )

        self.db.record_anomaly(
            item=item,
            hour=hour,
            expected=pattern.probability,
            samples=pattern.samples,
            message=message,
            evidence={
                "learned_probability": round(pattern.probability, 3),
                "observed_day_hours": pattern.samples,
                "mean_fraction": round(pattern.mean_fraction, 3),
                "observed_today": observed,
                "min_probability": self.min_probability,
                "min_samples": self.min_samples,
            },
            epoch=epoch,
        )
        logger.info("Routine deviation: %s", message)
        return deviation
