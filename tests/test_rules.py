"""
Unit tests for the decision layer.

These run anywhere: no camera, no GPU, no model weights. They are the proof
that the two rules behave the way the proposal claims, including the
uncertainty handling.

    pytest -v
"""

from __future__ import annotations

import pytest

from app.rules import ClutterLevel, DecisionEngine, ItemState


def make_engine(**overrides) -> DecisionEngine:
    kwargs = dict(
        essential_items=["Keys", "Mobile phone", "Wallet"],
        clutter_warning_threshold=8,
        clutter_alert_threshold=11,
        buffer_size=30,
        presence_frames_required=5,
        missing_frames_required=5,
        alert_cooldown_seconds=0,  # off by default so tests stay readable
    )
    kwargs.update(overrides)
    return DecisionEngine(**kwargs)


# ---- rule 1: clutter -------------------------------------------------


def test_clear_desk_is_clear():
    engine = make_engine()
    result = engine.evaluate(["Laptop", "Mouse", "Pen"])
    assert result.clutter_level is ClutterLevel.CLEAR
    assert result.object_count == 3
    assert result.alerts == []


def test_crossing_warning_threshold_raises_warning():
    engine = make_engine()
    result = engine.evaluate(["Pen"] * 8)
    assert result.clutter_level is ClutterLevel.CLUTTERED
    assert len(result.alerts) == 1
    assert result.alerts[0].severity == "warning"


def test_crossing_alert_threshold_raises_critical():
    engine = make_engine()
    result = engine.evaluate(["Pen"] * 11)
    assert result.clutter_level is ClutterLevel.OVERLOADED
    assert result.alerts[0].severity == "critical"


def test_clutter_alert_does_not_repeat_at_the_same_level():
    engine = make_engine()
    first = engine.evaluate(["Pen"] * 9)
    second = engine.evaluate(["Pen"] * 9)
    assert len(first.alerts) == 1
    assert second.alerts == []  # still cluttered, but no new escalation


def test_clutter_escalates_from_warning_to_critical():
    engine = make_engine()
    engine.evaluate(["Pen"] * 9)            # CLUTTERED
    result = engine.evaluate(["Pen"] * 12)  # OVERLOADED
    assert result.clutter_level is ClutterLevel.OVERLOADED
    assert len(result.alerts) == 1
    assert result.alerts[0].severity == "critical"


def test_counts_by_class():
    engine = make_engine()
    result = engine.evaluate(["Pen", "Pen", "Laptop"])
    assert result.counts_by_class == {"Pen": 2, "Laptop": 1}


# ---- rule 2: missing essential item ----------------------------------


def test_item_is_unknown_before_enough_evidence():
    engine = make_engine(presence_frames_required=5)
    for _ in range(4):
        result = engine.evaluate(["Keys"])
    assert result.items["Keys"].state is ItemState.UNKNOWN
    assert result.warming_up is True


def test_item_becomes_present_after_enough_frames():
    engine = make_engine(presence_frames_required=5)
    for _ in range(5):
        result = engine.evaluate(["Keys"])
    assert result.items["Keys"].state is ItemState.PRESENT
    assert result.items["Keys"].established is True


def test_never_seen_item_never_fires_missing():
    """An item that was never on the desk cannot go 'missing'."""
    engine = make_engine()
    for _ in range(50):
        result = engine.evaluate(["Laptop"])
    assert result.items["Keys"].state is ItemState.UNKNOWN
    assert result.alerts == []


def test_missing_alert_fires_after_consecutive_absence():
    engine = make_engine(presence_frames_required=5, missing_frames_required=5)
    for _ in range(5):
        engine.evaluate(["Keys", "Laptop"])     # establish

    alerts = []
    for _ in range(6):
        alerts.extend(engine.evaluate(["Laptop"]).alerts)  # keys gone

    missing = [a for a in alerts if a.alert_type.value == "ITEM_MISSING"]
    assert len(missing) == 1
    assert missing[0].item == "Keys"
    assert "Keys" in missing[0].message


def test_brief_occlusion_does_not_fire():
    """A hand passing over the desk for 3 frames must not trigger an alert."""
    engine = make_engine(presence_frames_required=5, missing_frames_required=5)
    for _ in range(5):
        engine.evaluate(["Keys", "Laptop"])

    alerts = []
    for _ in range(3):                                   # occluded
        result = engine.evaluate(["Laptop"])
        alerts.extend(result.alerts)
    assert alerts == []
    assert result.items["Keys"].state is ItemState.PRESENT  # held, not guessed

    result = engine.evaluate(["Keys", "Laptop"])         # reappears
    assert result.items["Keys"].state is ItemState.PRESENT
    assert result.alerts == []


def test_missing_alert_does_not_repeat_every_frame():
    engine = make_engine(presence_frames_required=5, missing_frames_required=5)
    for _ in range(5):
        engine.evaluate(["Keys"])

    alerts = []
    for _ in range(30):
        alerts.extend(engine.evaluate([]).alerts)

    missing = [a for a in alerts if a.alert_type.value == "ITEM_MISSING"]
    assert len(missing) == 1  # one event, one alert


def test_item_recovers_after_returning():
    engine = make_engine(presence_frames_required=5, missing_frames_required=5)
    for _ in range(5):
        engine.evaluate(["Wallet"])
    for _ in range(6):
        engine.evaluate([])
    assert engine._items["Wallet"].state is ItemState.MISSING

    for _ in range(2):
        result = engine.evaluate(["Wallet"])
    assert result.items["Wallet"].state is ItemState.PRESENT


# ---- cooldown --------------------------------------------------------


def test_cooldown_suppresses_repeat_alerts():
    engine = make_engine(alert_cooldown_seconds=60)
    first = engine.evaluate(["Pen"] * 9, timestamp=1000.0)
    engine.evaluate(["Pen"] * 2, timestamp=1001.0)       # back to CLEAR
    second = engine.evaluate(["Pen"] * 9, timestamp=1002.0)  # re-escalate quickly
    assert len(first.alerts) == 1
    assert second.alerts == []  # inside the cooldown window


def test_alert_allowed_again_after_cooldown():
    engine = make_engine(alert_cooldown_seconds=60)
    engine.evaluate(["Pen"] * 9, timestamp=1000.0)
    engine.evaluate(["Pen"] * 2, timestamp=1001.0)
    result = engine.evaluate(["Pen"] * 9, timestamp=1100.0)  # 100s later
    assert len(result.alerts) == 1


# ---- configuration ---------------------------------------------------


def test_changing_essential_items_keeps_existing_state():
    engine = make_engine()
    for _ in range(5):
        engine.evaluate(["Keys"])
    engine.set_essential_items(["Keys", "Glasses"])
    assert engine._items["Keys"].established is True
    assert engine._items["Glasses"].established is False
    assert "Wallet" not in engine._items


def test_reset_clears_state():
    engine = make_engine()
    for _ in range(5):
        engine.evaluate(["Keys"])
    engine.reset()
    assert engine._items["Keys"].state is ItemState.UNKNOWN
    assert engine._items["Keys"].established is False


def test_uncertain_detections_are_reported_but_not_counted():
    engine = make_engine()
    result = engine.evaluate(["Laptop"], uncertain_labels=["Pen", "Keys"])
    assert result.object_count == 1          # only confident detections count
    assert result.uncertain_count == 2
    assert result.items["Keys"].state is ItemState.UNKNOWN  # low-conf keys ignored
