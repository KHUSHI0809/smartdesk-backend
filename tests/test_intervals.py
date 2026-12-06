"""
Interval tracking.

The detector flickers, so these tests are mostly about what the tracker
refuses to do: open an interval on a single sighting, close one on a single
dropped frame, or lose the real start and end times to debounce lag.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.database import Database
from app.intervals import IntervalTracker


@pytest.fixture
def db():
    tmp = tempfile.mkdtemp()
    database = Database(str(Path(tmp) / "t.db"))
    yield database
    database.close()


@pytest.fixture
def tracker(db):
    return IntervalTracker(db, present_frames=3, absent_frames=5)


def feed(tracker, labels_per_frame, start=1000.0, step=1.0):
    t = start
    for labels in labels_per_frame:
        tracker.update([(l, 0.8) for l in labels], t)
        t += step
    return t


def test_one_sighting_does_not_open_an_interval(tracker, db):
    feed(tracker, [["Keys"]])
    assert db.all_intervals() == []


def test_interval_opens_after_the_streak(tracker, db):
    feed(tracker, [["Keys"]] * 3)
    rows = db.all_intervals()
    assert len(rows) == 1
    assert rows[0]["item"] == "Keys"
    assert rows[0]["end_epoch"] is None  # still open


def test_interval_start_is_backdated_to_first_sighting(tracker, db):
    """
    The interval should begin when the item was first seen, not when the
    debounce streak happened to complete three frames later.
    """
    feed(tracker, [["Keys"]] * 3, start=1000.0, step=1.0)
    rows = db.all_intervals()
    assert rows[0]["start_epoch"] == 1000.0


def test_single_dropped_frame_does_not_close_the_interval(tracker, db):
    feed(tracker, [["Keys"]] * 3 + [[]] + [["Keys"]] * 3)
    rows = db.all_intervals()
    assert len(rows) == 1, "a dropped frame should not fragment the interval"
    assert rows[0]["end_epoch"] is None


def test_interval_closes_after_sustained_absence(tracker, db):
    feed(tracker, [["Keys"]] * 3 + [[]] * 6)
    rows = db.all_intervals()
    assert len(rows) == 1
    assert rows[0]["end_epoch"] is not None


def test_interval_end_is_last_actual_sighting(tracker, db):
    """
    Closing should record when the item was last seen, not when the tracker
    finally decided it was gone five frames later.
    """
    end_of_presence = feed(tracker, [["Keys"]] * 3, start=1000.0, step=1.0) - 1.0
    feed(tracker, [[]] * 6, start=end_of_presence + 1.0, step=1.0)
    rows = db.all_intervals()
    assert rows[0]["end_epoch"] == end_of_presence


def test_reappearance_opens_a_second_interval(tracker, db):
    feed(tracker, [["Keys"]] * 3 + [[]] * 6 + [["Keys"]] * 3)
    rows = db.all_intervals()
    assert len(rows) == 2
    assert rows[0]["end_epoch"] is not None
    assert rows[1]["end_epoch"] is None


def test_tracks_every_class_not_just_essentials(tracker, db):
    feed(tracker, [["Keys", "Laptop", "Pen"]] * 3)
    items = {r["item"] for r in db.all_intervals()}
    assert items == {"Keys", "Laptop", "Pen"}


def test_duplicate_labels_in_one_frame_collapse(tracker, db):
    """Two pens on the desk is still one 'Pen was present' interval."""
    for t in range(3):
        tracker.update([("Pen", 0.8), ("Pen", 0.7)], 1000.0 + t)
    assert len(db.all_intervals()) == 1


def test_flush_closes_open_intervals(tracker, db):
    feed(tracker, [["Keys"]] * 3)
    tracker.flush(2000.0)
    rows = db.all_intervals()
    assert rows[0]["end_epoch"] is not None


def test_recover_closes_intervals_left_open_by_a_crash(db):
    """
    Simulates a power cut: an interval is open and the process dies. On the
    next start it must be closed at the last recorded frame, not left running
    forever.
    """
    db.record_frame(1, 0, "CLEAR", [], epoch=1500.0)
    db.open_interval("Keys", 1000.0, 0.8)

    fresh = IntervalTracker(db, present_frames=3, absent_frames=5)
    assert fresh.recover() == 1

    rows = db.all_intervals()
    assert rows[0]["end_epoch"] == 1500.0


def test_mean_confidence_accumulates(tracker, db):
    for t in range(4):
        tracker.update([("Keys", 0.6)], 1000.0 + t)
    rows = db.all_intervals()
    assert 0.5 < rows[0]["mean_conf"] < 0.7
