"""
The query catalog, the deviation rule, and the answer templates.

Run against a seeded database with known contents, so every number in an
answer can be checked rather than eyeballed.
"""

from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.answers import template
from app.database import Database
from app.deviation import DeviationDetector
from app.queries import Intent, QueryCatalog
from app.routines import RoutineModel

HOUR = 3600.0


@pytest.fixture
def db():
    tmp = tempfile.mkdtemp()
    database = Database(str(Path(tmp) / "t.db"))
    yield database
    database.close()


@pytest.fixture
def routines(db):
    return RoutineModel(
        db, timezone_name="UTC", frame_interval=1.0,
        min_coverage_seconds=600.0, min_samples=3, cache_seconds=0.0,
    )


@pytest.fixture
def catalog(db, routines):
    return QueryCatalog(db, routines)


NOW = 1_800_000_000.0   # a fixed "now" so the arithmetic is reproducible


# ---- last seen -------------------------------------------------------


def test_last_seen_for_an_item_still_on_the_desk(db, catalog):
    interval_id = db.open_interval("Keys", NOW - 2 * HOUR, 0.9)
    result = catalog.last_seen("Keys", now=NOW)

    assert result.found
    assert result.data["still_present"] is True
    assert "on the desk right now" in template(result)


def test_last_seen_for_an_item_that_left(db, catalog):
    interval_id = db.open_interval("Keys", NOW - 5 * HOUR, 0.9)
    db.close_interval(interval_id, NOW - 3 * HOUR)

    result = catalog.last_seen("Keys", now=NOW)
    assert result.found
    assert result.data["still_present"] is False
    assert result.data["ago_seconds"] == pytest.approx(3 * HOUR)
    assert "3h 00m" in template(result)


def test_last_seen_for_an_item_never_observed(db, catalog):
    result = catalog.last_seen("Wallet", now=NOW)
    assert result.found is False
    assert "never been detected" in template(result)


def test_last_seen_picks_the_most_recent_of_several(db, catalog):
    old = db.open_interval("Keys", NOW - 50 * HOUR, 0.8)
    db.close_interval(old, NOW - 49 * HOUR)
    recent = db.open_interval("Keys", NOW - 4 * HOUR, 0.8)
    db.close_interval(recent, NOW - 2 * HOUR)

    result = catalog.last_seen("Keys", now=NOW)
    assert result.data["ago_seconds"] == pytest.approx(2 * HOUR)


# ---- presence over a period -----------------------------------------


def test_presence_sums_separate_stretches(db, catalog):
    for offset in (10, 6, 3):
        interval_id = db.open_interval("Laptop", NOW - offset * HOUR, 0.9)
        db.close_interval(interval_id, NOW - (offset - 1) * HOUR)

    result = catalog.presence_over_period("Laptop", days=1, now=NOW)
    assert result.data["appearances"] == 3
    assert result.data["present_seconds"] == pytest.approx(3 * HOUR)


def test_presence_clips_to_the_window(db, catalog):
    """An interval that began before the window counts only its visible part."""
    interval_id = db.open_interval("Laptop", NOW - 48 * HOUR, 0.9)
    db.close_interval(interval_id, NOW - 20 * HOUR)

    result = catalog.presence_over_period("Laptop", days=1, now=NOW)
    assert result.data["present_seconds"] == pytest.approx(4 * HOUR)


def test_presence_with_nothing_found(db, catalog):
    result = catalog.presence_over_period("Wallet", days=7, now=NOW)
    assert result.found is False
    assert "not on the desk" in template(result)


# ---- missing frequency ----------------------------------------------


def test_missing_frequency_counts_alerts(db, catalog):
    for day in range(3):
        db.record_alert(
            "ITEM_MISSING", "critical", "Don't forget your Keys.",
            item="Keys", epoch=NOW - day * 24 * HOUR,
        )
    result = catalog.missing_frequency("Keys", days=7, now=NOW)
    assert result.data["alert_count"] == 3
    assert "3 times" in template(result)


def test_missing_frequency_ignores_other_items(db, catalog):
    db.record_alert("ITEM_MISSING", "critical", "x", item="Wallet", epoch=NOW - HOUR)
    result = catalog.missing_frequency("Keys", days=7, now=NOW)
    assert result.data["alert_count"] == 0
    assert "haven't left" in template(result)


def test_missing_frequency_ignores_old_alerts(db, catalog):
    db.record_alert("ITEM_MISSING", "critical", "x", item="Keys",
                    epoch=NOW - 30 * 24 * HOUR)
    result = catalog.missing_frequency("Keys", days=7, now=NOW)
    assert result.data["alert_count"] == 0


# ---- clutter ---------------------------------------------------------


def test_clutter_summary(db, catalog):
    for i in range(10):
        db.record_frame(i, 0, "CLEAR", [], epoch=NOW - i * 60)
    result = catalog.clutter_summary(days=1, now=NOW)
    assert result.data["max_objects"] == 9
    assert result.data["avg_objects"] == pytest.approx(4.5)


def test_clutter_with_no_data(db, catalog):
    result = catalog.clutter_summary(days=1, now=NOW)
    assert result.found is False
    assert "no observations" in template(result).lower()


# ---- intents that need an item --------------------------------------


def test_item_intent_without_an_item_is_refused(catalog):
    result = catalog.run(Intent.LAST_SEEN, item=None)
    assert result.found is False
    assert "needs an item" in result.note


# ---- the deviation rule ---------------------------------------------


def seed_routine(db, item="Laptop", hour=9, days=6, frames=600):
    """A solid habit: present at `hour` on every observed day."""
    base = datetime(2026, 11, 2, 0, 0, tzinfo=timezone.utc).timestamp()
    for day in range(days):
        start = base + day * 24 * HOUR + hour * HOUR
        for i in range(frames):
            db.record_frame(1, 0, "CLEAR", [], epoch=start + i * (HOUR / frames))
        interval_id = db.open_interval(item, start, 0.9)
        db.close_interval(interval_id, start + HOUR)
    return base


def test_no_deviation_without_enough_history(db, routines):
    seed_routine(db, days=2)
    detector = DeviationDetector(db, routines, min_samples=5, min_hour_coverage=600.0)
    assert detector.check(["Laptop"], now=time.time()) == []


def test_no_deviation_when_the_hour_is_not_covered(db, routines):
    """
    Right after a reboot there are no frames this hour. That must not look
    like the desk being empty.
    """
    seed_routine(db, days=6)
    detector = DeviationDetector(db, routines, min_samples=3, min_hour_coverage=600.0)
    assert detector.check(["Laptop"], now=time.time()) == []


def test_deviation_fires_when_a_habit_is_broken(db, routines):
    base = seed_routine(db, item="Laptop", hour=9, days=6)

    # Today, same hour, the system is watching but the laptop never appears.
    today = base + 6 * 24 * HOUR + 9 * HOUR
    for i in range(600):
        db.record_frame(0, 0, "CLEAR", [], epoch=today + i)
    now = today + 1200

    detector = DeviationDetector(db, routines, min_samples=3,
                                 min_hour_coverage=600.0, cooldown_seconds=0.0)
    found = detector.check(["Laptop"], now=now)

    assert len(found) == 1
    assert found[0].item == "Laptop"
    # Today's own absence is already an observation, so the learned
    # probability is 6 of 7 rather than a clean 1.0.
    assert found[0].expected == pytest.approx(6 / 7)
    assert found[0].samples == 7
    assert "normally on your desk" in found[0].message
    assert len(db.recent_anomalies()) == 1


def test_no_deviation_when_the_item_is_there(db, routines):
    base = seed_routine(db, item="Laptop", hour=9, days=6)
    today = base + 6 * 24 * HOUR + 9 * HOUR
    for i in range(600):
        db.record_frame(1, 0, "CLEAR", [], epoch=today + i)
    interval_id = db.open_interval("Laptop", today, 0.9)
    db.close_interval(interval_id, today + 1800)

    detector = DeviationDetector(db, routines, min_samples=3,
                                 min_hour_coverage=600.0, cooldown_seconds=0.0)
    assert detector.check(["Laptop"], now=today + 1200) == []


def test_cooldown_prevents_repeat_alerts(db, routines):
    base = seed_routine(db, item="Laptop", hour=9, days=6)
    today = base + 6 * 24 * HOUR + 9 * HOUR
    for i in range(600):
        db.record_frame(0, 0, "CLEAR", [], epoch=today + i)
    now = today + 1200

    detector = DeviationDetector(db, routines, min_samples=3,
                                 min_hour_coverage=600.0, cooldown_seconds=3 * HOUR)
    assert len(detector.check(["Laptop"], now=now)) == 1
    assert detector.check(["Laptop"], now=now + 60) == []


def test_check_is_throttled_between_calls(db, routines):
    detector = DeviationDetector(db, routines, check_interval=300.0)
    detector.maybe_check([], now=1000.0)
    assert detector.due(1000.0 + 10) is False
    assert detector.due(1000.0 + 400) is True
