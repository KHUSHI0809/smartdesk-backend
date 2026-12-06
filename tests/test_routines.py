"""
The routine model.

Built from synthetic intervals with known answers, so the arithmetic is
checkable. The important cases are the ones about absent data: an hour the
system did not observe must not count as an hour the desk was empty.
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.database import Database
from app.routines import RoutineModel

HOUR = 3600.0
# A Monday midnight UTC, so hour buckets line up with hours of the day.
BASE = datetime(2026, 11, 2, 0, 0, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def db():
    tmp = tempfile.mkdtemp()
    database = Database(str(Path(tmp) / "t.db"))
    yield database
    database.close()


def observe(db, day: int, hour: int, frames: int = 600):
    """Record enough frames that the hour counts as observed."""
    start = BASE + day * 24 * HOUR + hour * HOUR
    for i in range(frames):
        db.record_frame(1, 0, "CLEAR", [], epoch=start + i * (HOUR / frames))


def present(db, item: str, day: int, hour: int, fraction: float = 1.0):
    start = BASE + day * 24 * HOUR + hour * HOUR
    interval_id = db.open_interval(item, start, 0.8)
    db.close_interval(interval_id, start + HOUR * fraction)


def model(db, **kwargs):
    defaults = dict(
        timezone_name="UTC",
        frame_interval=1.0,      # 600 frames -> 600s observed, above the floor
        min_coverage_seconds=600.0,
        presence_fraction=0.5,
        min_samples=3,
        cache_seconds=0.0,
    )
    defaults.update(kwargs)
    return RoutineModel(db, **defaults)


# ---- the basic arithmetic -------------------------------------------


def test_item_present_every_observed_day_has_probability_one(db):
    for day in range(5):
        observe(db, day, 9)
        present(db, "Laptop", day, 9)

    pattern = model(db).pattern("Laptop", 9)
    assert pattern is not None
    assert pattern.probability == 1.0
    assert pattern.samples == 5
    assert pattern.reliable is True


def test_item_present_half_the_days(db):
    for day in range(4):
        observe(db, day, 9)
        if day % 2 == 0:
            present(db, "Keys", day, 9)

    pattern = model(db).pattern("Keys", 9)
    assert pattern.probability == 0.5
    assert pattern.samples == 4


def test_brief_presence_does_not_count_as_present(db):
    """
    Ten minutes in an hour is not "the laptop was here at 9am". The default
    requires half the observed hour.
    """
    for day in range(4):
        observe(db, day, 9)
        present(db, "Laptop", day, 9, fraction=1 / 6)

    pattern = model(db).pattern("Laptop", 9)
    assert pattern.probability == 0.0
    assert pattern.mean_fraction == pytest.approx(1 / 6, abs=0.02)


# ---- coverage, the part that matters --------------------------------


def test_unobserved_hours_are_not_counted_as_absence(db):
    """
    The device was off on days 2 and 3. Those days must not drag the
    probability down; they are missing data, not an empty desk.
    """
    for day in (0, 1, 4):
        observe(db, day, 9)
        present(db, "Laptop", day, 9)
    # days 2 and 3: nothing recorded at all

    pattern = model(db).pattern("Laptop", 9)
    assert pattern.probability == 1.0
    assert pattern.samples == 3, "only observed days should count"


def test_thinly_covered_hours_are_excluded(db):
    """An hour with a handful of frames is below the coverage floor."""
    observe(db, 0, 9, frames=600)
    present(db, "Laptop", 0, 9)
    observe(db, 1, 9, frames=30)      # 30s of running: not enough

    pattern = model(db).pattern("Laptop", 9)
    assert pattern.samples == 1


def test_no_observations_gives_an_empty_model(db):
    built = model(db)
    built.build()
    assert built.items() == []
    assert built.coverage()["observed_hours"] == 0


# ---- reliability -----------------------------------------------------


def test_sparse_history_is_marked_unreliable(db):
    for day in range(2):
        observe(db, day, 9)
        present(db, "Keys", day, 9)

    pattern = model(db, min_samples=5).pattern("Keys", 9)
    assert pattern.samples == 2
    assert pattern.reliable is False, "two days is not a routine"


def test_enough_history_is_marked_reliable(db):
    for day in range(6):
        observe(db, day, 9)
        present(db, "Keys", day, 9)

    assert model(db, min_samples=5).pattern("Keys", 9).reliable is True


# ---- hours are kept apart -------------------------------------------


def test_hours_are_modelled_separately(db):
    for day in range(4):
        observe(db, day, 9)
        observe(db, day, 22)
        present(db, "Laptop", day, 9)      # mornings only

    built = model(db)
    assert built.pattern("Laptop", 9).probability == 1.0
    assert built.pattern("Laptop", 22).probability == 0.0


def test_interval_spanning_two_hours_counts_in_both(db):
    for day in range(4):
        observe(db, day, 9)
        observe(db, day, 10)
        start = BASE + day * 24 * HOUR + 9 * HOUR
        interval_id = db.open_interval("Laptop", start, 0.8)
        db.close_interval(interval_id, start + 2 * HOUR)

    built = model(db)
    assert built.pattern("Laptop", 9).probability == 1.0
    assert built.pattern("Laptop", 10).probability == 1.0


# ---- timezone --------------------------------------------------------


def test_timezone_shifts_the_hour_buckets(db):
    """
    14:00 UTC is 09:00 in New York. A model built in the wrong zone would
    report the user's morning habits as afternoon ones.
    """
    for day in range(4):
        observe(db, day, 14)
        present(db, "Laptop", day, 14)

    utc = model(db, timezone_name="UTC")
    assert utc.pattern("Laptop", 14).probability == 1.0

    ny = model(db, timezone_name="America/New_York")
    assert ny.pattern("Laptop", 9).probability == 1.0
    assert ny.pattern("Laptop", 14) is None or ny.pattern("Laptop", 14).probability == 0.0


def test_bad_timezone_falls_back_to_utc_without_crashing(db):
    observe(db, 0, 9)
    present(db, "Laptop", 0, 9)
    built = model(db, timezone_name="Not/AZone")
    built.build()
    assert built.pattern("Laptop", 9) is not None


# ---- caching ---------------------------------------------------------


def test_cache_prevents_constant_rebuilds(db):
    observe(db, 0, 9)
    present(db, "Laptop", 0, 9)

    built = model(db, cache_seconds=600.0)
    built.build()
    first = built._built_at

    built.ensure_fresh()
    assert built._built_at == first, "should not rebuild inside the cache window"


def test_open_interval_counts_up_to_now(db):
    """An item still on the desk should count toward the current hour."""
    import time
    now = time.time()
    bucket_start = (now // HOUR) * HOUR
    for i in range(600):
        db.record_frame(1, 0, "CLEAR", [], epoch=bucket_start + i)
    db.open_interval("Laptop", bucket_start, 0.8)   # never closed

    built = model(db)
    built.build()
    hour = built.local_hour_now(now)
    pattern = built.pattern("Laptop", hour)
    assert pattern is not None and pattern.mean_fraction > 0
