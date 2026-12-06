"""
Presence-interval tracking.

Turns a stream of per-frame detections into one database row per continuous
stretch an item was on the desk. This is the data the routine model and every
recall question are built on.

Two things make this worth its own module rather than a few lines in the
pipeline:

  Debounce. The detector flickers. Without smoothing, a single dropped frame
  would close an interval and open a new one, and a few hours of running would
  produce tens of thousands of fragments instead of a handful of intervals.
  An item has to be seen for `present_frames` consecutive frames before an
  interval opens, and missed for `absent_frames` consecutive frames before it
  closes. The interval is then back-dated to when the item was first and last
  actually seen, not to when the streak completed.

  Scope. Project 1's decision engine only tracks the handful of items the user
  marked essential. Intervals cover every class the model detects, because the
  routine view should be able to show any of them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


@dataclass
class _Track:
    """In-memory state for one item."""

    present_streak: int = 0
    absent_streak: int = 0
    open_id: Optional[int] = None       # database row while an interval is open
    first_seen: Optional[float] = None  # candidate start, before the streak qualifies
    last_seen: Optional[float] = None   # most recent frame the item appeared in
    conf_sum: float = 0.0
    conf_n: int = 0

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / self.conf_n if self.conf_n else 0.0


class IntervalTracker:
    def __init__(
        self,
        database,
        present_frames: int = 3,
        absent_frames: int = 5,
    ) -> None:
        self.db = database
        self.present_frames = present_frames
        self.absent_frames = absent_frames
        self._tracks: Dict[str, _Track] = {}

    # ---- lifecycle ---------------------------------------------------

    def recover(self) -> int:
        """
        Close intervals left hanging by an unclean shutdown. Called once at
        startup, before any frames are processed.
        """
        closed = self.db.close_dangling_intervals()
        if closed:
            logger.info("Closed %d interval(s) left open by a previous run", closed)
        return closed

    def flush(self, now: float) -> None:
        """Close every open interval. Called on clean shutdown."""
        for item, track in self._tracks.items():
            if track.open_id is not None:
                end = track.last_seen if track.last_seen is not None else now
                self.db.close_interval(track.open_id, end)
                track.open_id = None
        logger.info("Flushed open intervals")

    # ---- per frame ---------------------------------------------------

    def update(
        self,
        detections: Sequence[Tuple[str, float]],
        now: float,
    ) -> None:
        """
        Feed one frame. `detections` is (label, confidence) for every confident
        detection in that frame; repeats of the same label are collapsed, since
        an interval records that an item was present, not how many there were.
        """
        best: Dict[str, float] = {}
        for label, conf in detections:
            if conf > best.get(label, 0.0):
                best[label] = conf

        # Any item we have state for, plus anything new in this frame.
        for item in set(self._tracks) | set(best):
            track = self._tracks.setdefault(item, _Track())
            if item in best:
                self._saw(item, track, best[item], now)
            else:
                self._missed(item, track, now)

    def _saw(self, item: str, track: _Track, conf: float, now: float) -> None:
        track.present_streak += 1
        track.absent_streak = 0
        track.last_seen = now
        track.conf_sum += conf
        track.conf_n += 1

        if track.first_seen is None:
            track.first_seen = now

        if track.open_id is None and track.present_streak >= self.present_frames:
            # Back-date the interval to the first sighting of this streak, not
            # to the frame where the streak happened to qualify.
            track.open_id = self.db.open_interval(
                item=item,
                start_epoch=track.first_seen,
                mean_conf=track.mean_conf,
            )
            logger.debug("Interval opened for %s at %.0f", item, track.first_seen)
        elif track.open_id is not None:
            self.db.touch_interval(track.open_id, conf)

    def _missed(self, item: str, track: _Track, now: float) -> None:
        track.absent_streak += 1
        track.present_streak = 0

        if track.absent_streak < self.absent_frames:
            # Might just be a dropped frame. Hold the interval open.
            return

        if track.open_id is not None:
            # End the interval when the item was last actually seen, not when
            # we finally decided it was gone.
            end = track.last_seen if track.last_seen is not None else now
            self.db.close_interval(track.open_id, end)
            logger.debug("Interval closed for %s at %.0f", item, end)
            track.open_id = None

        track.first_seen = None
        track.conf_sum = 0.0
        track.conf_n = 0

    # ---- introspection -----------------------------------------------

    def open_items(self) -> List[str]:
        return [i for i, t in self._tracks.items() if t.open_id is not None]

    def snapshot(self) -> Dict[str, Dict[str, object]]:
        return {
            item: {
                "open": track.open_id is not None,
                "present_streak": track.present_streak,
                "absent_streak": track.absent_streak,
                "last_seen": track.last_seen,
            }
            for item, track in self._tracks.items()
        }
