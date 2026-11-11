"""
The decision layer.

This module is the part of SmartDesk that turns detections into decisions.
It holds no camera code and no model code, which means it can be unit tested
against synthetic detections (see tests/test_rules.py).

Two rules, as described in the proposal:

  Rule 1 - Clutter alert
      Count the confident detections in the frame. Below the warning
      threshold the desk is CLEAR; at or above it, CLUTTERED; at or above
      the alert threshold, OVERLOADED.

  Rule 2 - Missing essential item
      The user marks some classes as essential. An item has to be seen for
      N consecutive frames before the system will claim it is on the desk
      (until then its state is UNKNOWN, not PRESENT). Once established, it
      must then be absent for M consecutive frames before a MISSING alert
      fires. That consecutive-frame requirement is what rejects a hand
      passing over the desk or a single dropped detection.

Uncertainty is handled in three places:
  * detections below the confidence threshold are never counted (the
    detector separates them into an "uncertain" list that is reported
    to the user but not acted on),
  * an item with too little history is UNKNOWN rather than assumed absent,
  * a cooldown stops one real event from producing a stream of alerts.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Sequence


class ClutterLevel(str, Enum):
    CLEAR = "CLEAR"
    CLUTTERED = "CLUTTERED"
    OVERLOADED = "OVERLOADED"


class ItemState(str, Enum):
    UNKNOWN = "UNKNOWN"      # not enough evidence yet
    PRESENT = "PRESENT"      # established on the desk
    MISSING = "MISSING"      # was established, now gone for M frames


class AlertType(str, Enum):
    CLUTTER = "CLUTTER"
    ITEM_MISSING = "ITEM_MISSING"


@dataclass
class Alert:
    alert_type: AlertType
    severity: str
    message: str
    item: Optional[str] = None
    object_count: Optional[int] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_type": self.alert_type.value,
            "severity": self.severity,
            "message": self.message,
            "item": self.item,
            "object_count": self.object_count,
            "evidence": self.evidence,
        }


@dataclass
class ItemStatus:
    name: str
    state: ItemState = ItemState.UNKNOWN
    present_streak: int = 0
    absent_streak: int = 0
    established: bool = False
    last_seen: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state.value,
            "present_streak": self.present_streak,
            "absent_streak": self.absent_streak,
            "established": self.established,
            "last_seen": self.last_seen,
        }


@dataclass
class DecisionResult:
    """Everything the backend knows after one frame."""

    timestamp: float
    object_count: int
    uncertain_count: int
    clutter_level: ClutterLevel
    counts_by_class: Dict[str, int]
    items: Dict[str, ItemStatus]
    alerts: List[Alert]
    warming_up: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "object_count": self.object_count,
            "uncertain_count": self.uncertain_count,
            "clutter_level": self.clutter_level.value,
            "counts_by_class": self.counts_by_class,
            "items": {k: v.to_dict() for k, v in self.items.items()},
            "alerts": [a.to_dict() for a in self.alerts],
            "warming_up": self.warming_up,
        }


class DecisionEngine:
    """Stateful rule evaluation across a rolling window of frames."""

    def __init__(
        self,
        essential_items: Sequence[str],
        clutter_warning_threshold: int = 8,
        clutter_alert_threshold: int = 11,
        buffer_size: int = 30,
        presence_frames_required: int = 5,
        missing_frames_required: int = 5,
        alert_cooldown_seconds: int = 60,
    ) -> None:
        self.clutter_warning_threshold = clutter_warning_threshold
        self.clutter_alert_threshold = clutter_alert_threshold
        self.buffer_size = buffer_size
        self.presence_frames_required = presence_frames_required
        self.missing_frames_required = missing_frames_required
        self.alert_cooldown_seconds = alert_cooldown_seconds

        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=buffer_size)
        self._items: Dict[str, ItemStatus] = {}
        self._last_alert_at: Dict[str, float] = {}
        self._last_clutter_level = ClutterLevel.CLEAR

        self.set_essential_items(essential_items)

    # ---- configuration ----------------------------------------------

    def set_essential_items(self, names: Sequence[str]) -> None:
        """Replace the essential-item list, keeping state for items that stay."""
        wanted = list(dict.fromkeys(names))  # de-duplicate, preserve order
        self._items = {
            name: self._items.get(name, ItemStatus(name=name)) for name in wanted
        }

    @property
    def essential_items(self) -> List[str]:
        return list(self._items.keys())

    def reset(self) -> None:
        self._buffer.clear()
        self._last_alert_at.clear()
        self._last_clutter_level = ClutterLevel.CLEAR
        for status in self._items.values():
            status.state = ItemState.UNKNOWN
            status.present_streak = 0
            status.absent_streak = 0
            status.established = False
            status.last_seen = None

    # ---- the rules ---------------------------------------------------

    def evaluate(
        self,
        labels: Sequence[str],
        uncertain_labels: Sequence[str] = (),
        timestamp: Optional[float] = None,
    ) -> DecisionResult:
        """
        Apply both rules to one frame.

        `labels` are the class names of the confident detections. Working
        from labels rather than Detection objects keeps this module free of
        any dependency on the detector, so it can be tested on its own.
        """
        now = time.time() if timestamp is None else timestamp
        labels = list(labels)
        object_count = len(labels)

        counts_by_class: Dict[str, int] = {}
        for label in labels:
            counts_by_class[label] = counts_by_class.get(label, 0) + 1

        self._buffer.append({"timestamp": now, "labels": labels, "count": object_count})

        alerts: List[Alert] = []
        clutter_level = self._evaluate_clutter(object_count, now, alerts)
        self._evaluate_items(counts_by_class, now, alerts)

        # "Warming up" means the engine has not yet seen enough frames to
        # establish anything, not that some item happens to be absent. An
        # essential item the user listed but never put on the desk stays
        # UNKNOWN on its own row; it must not hold the whole UI in a
        # calibrating state forever.
        warming_up = len(self._buffer) < self.presence_frames_required

        return DecisionResult(
            timestamp=now,
            object_count=object_count,
            uncertain_count=len(uncertain_labels),
            clutter_level=clutter_level,
            counts_by_class=counts_by_class,
            items=dict(self._items),
            alerts=alerts,
            warming_up=warming_up,
        )

    # -- rule 1 --------------------------------------------------------

    def _evaluate_clutter(
        self, object_count: int, now: float, alerts: List[Alert]
    ) -> ClutterLevel:
        if object_count >= self.clutter_alert_threshold:
            level = ClutterLevel.OVERLOADED
        elif object_count >= self.clutter_warning_threshold:
            level = ClutterLevel.CLUTTERED
        else:
            level = ClutterLevel.CLEAR

        # Only fire when the level gets worse, and respect the cooldown.
        severity_order = {
            ClutterLevel.CLEAR: 0,
            ClutterLevel.CLUTTERED: 1,
            ClutterLevel.OVERLOADED: 2,
        }
        escalated = severity_order[level] > severity_order[self._last_clutter_level]

        if escalated and self._cooldown_ok(f"clutter:{level.value}", now):
            severity = "warning" if level is ClutterLevel.CLUTTERED else "critical"
            alerts.append(
                Alert(
                    alert_type=AlertType.CLUTTER,
                    severity=severity,
                    message=(
                        f"Workspace is {level.value.lower()}: "
                        f"{object_count} objects detected "
                        f"(threshold {self.clutter_warning_threshold})."
                    ),
                    object_count=object_count,
                    evidence={
                        "object_count": object_count,
                        "warning_threshold": self.clutter_warning_threshold,
                        "alert_threshold": self.clutter_alert_threshold,
                        "previous_level": self._last_clutter_level.value,
                    },
                )
            )
            self._mark_alert(f"clutter:{level.value}", now)

        self._last_clutter_level = level
        return level

    # -- rule 2 --------------------------------------------------------

    def _evaluate_items(
        self, counts_by_class: Dict[str, int], now: float, alerts: List[Alert]
    ) -> None:
        for name, status in self._items.items():
            seen = counts_by_class.get(name, 0) > 0

            if seen:
                status.present_streak += 1
                status.absent_streak = 0
                status.last_seen = now

                if not status.established:
                    if status.present_streak >= self.presence_frames_required:
                        status.established = True
                        status.state = ItemState.PRESENT
                    else:
                        status.state = ItemState.UNKNOWN
                else:
                    status.state = ItemState.PRESENT
            else:
                status.absent_streak += 1
                status.present_streak = 0

                if not status.established:
                    # Never seen it, so we cannot claim it went missing.
                    status.state = ItemState.UNKNOWN
                elif status.absent_streak > self.missing_frames_required:
                    was_missing = status.state is ItemState.MISSING
                    status.state = ItemState.MISSING
                    if not was_missing and self._cooldown_ok(f"missing:{name}", now):
                        alerts.append(
                            Alert(
                                alert_type=AlertType.ITEM_MISSING,
                                severity="critical",
                                message=f"Don't forget your {name}.",
                                item=name,
                                evidence={
                                    "item": name,
                                    "absent_frames": status.absent_streak,
                                    "frames_required": self.missing_frames_required,
                                    "last_seen": status.last_seen,
                                },
                            )
                        )
                        self._mark_alert(f"missing:{name}", now)
                else:
                    # Established, briefly absent, not yet past the threshold.
                    # Hold the last known state instead of guessing.
                    status.state = ItemState.PRESENT

    # ---- cooldown helpers --------------------------------------------

    def _cooldown_ok(self, key: str, now: float) -> bool:
        last = self._last_alert_at.get(key)
        return last is None or (now - last) >= self.alert_cooldown_seconds

    def _mark_alert(self, key: str, now: float) -> None:
        self._last_alert_at[key] = now

    # ---- introspection -----------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        latest = self._buffer[-1] if self._buffer else None
        return {
            "clutter_level": self._last_clutter_level.value,
            "object_count": latest["count"] if latest else 0,
            "items": {k: v.to_dict() for k, v in self._items.items()},
            "buffer_frames": len(self._buffer),
            "buffer_size": self.buffer_size,
            "thresholds": {
                "clutter_warning": self.clutter_warning_threshold,
                "clutter_alert": self.clutter_alert_threshold,
                "presence_frames_required": self.presence_frames_required,
                "missing_frames_required": self.missing_frames_required,
            },
        }
