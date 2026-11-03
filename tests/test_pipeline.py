"""
End-to-end test of the pipeline with a stubbed detector.

Proves the full path works without a camera, a GPU, or trained weights:
    frame -> detections -> decision rules -> SQLite -> alert record

The stub returns whatever labels the test tells it to, which lets us replay
a scenario (desk fills up, keys vanish) deterministically.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pytest

from app.config import Settings
from app.database import Database
from app.detector import Detection
from app.notifier import EmailNotifier
from app.pipeline import Pipeline
from app.rules import DecisionEngine


class StubDetector:
    """Stands in for Detector. Returns a scripted set of labels per frame."""

    def __init__(self) -> None:
        self.ready = True
        self.load_error = None
        self.class_names: List[str] = []
        self.last_inference_ms = 1.0
        self._next: Tuple[List[str], List[str]] = ([], [])

    def set_frame(self, labels: Sequence[str], uncertain: Sequence[str] = ()) -> None:
        self._next = (list(labels), list(uncertain))

    def predict(self, frame):
        labels, uncertain = self._next
        box = (10, 10, 50, 50)
        return (
            [Detection(label=l, confidence=0.9, bbox=box) for l in labels],
            [Detection(label=l, confidence=0.4, bbox=box) for l in uncertain],
        )

    @staticmethod
    def annotate(frame, confident, uncertain=None):
        from app.detector import Detector
        return Detector.annotate(frame, confident, uncertain)


@pytest.fixture
def pipeline():
    tmp = tempfile.mkdtemp()
    settings = Settings()
    settings.db_path = str(Path(tmp) / "test.db")
    settings.camera_enabled = False

    database = Database(settings.db_path)
    detector = StubDetector()
    engine = DecisionEngine(
        essential_items=["Keys", "Wallet"],
        clutter_warning_threshold=8,
        clutter_alert_threshold=11,
        presence_frames_required=3,
        missing_frames_required=3,
        alert_cooldown_seconds=0,
    )
    notifier = EmailNotifier("", 587, "", "", "", "", enabled=False)

    pipe = Pipeline(settings, detector, engine, database, notifier)
    yield pipe, detector, database
    database.close()


def blank_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_clean_desk_produces_no_alerts(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Laptop", "Mouse"])
    result = pipe.process_frame(blank_frame())

    assert result.clutter_level.value == "CLEAR"
    assert result.object_count == 2
    assert database.recent_alerts() == []


def test_cluttered_desk_writes_an_alert_to_the_database(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Pen"] * 9)
    pipe.process_frame(blank_frame())

    alerts = database.recent_alerts()
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "CLUTTER"
    assert alerts[0]["object_count"] == 9
    assert alerts[0]["evidence"]["warning_threshold"] == 8


def test_missing_keys_scenario_end_to_end(pipeline):
    """The demo scenario: keys on the desk, then gone."""
    pipe, detector, database = pipeline

    # Keys present for 3 frames -> established
    detector.set_frame(["Keys", "Laptop"])
    for _ in range(3):
        pipe.process_frame(blank_frame())

    # Keys gone for 4 frames -> alert on the 4th
    detector.set_frame(["Laptop"])
    for _ in range(4):
        result = pipe.process_frame(blank_frame())

    assert result.items["Keys"].state.value == "MISSING"

    missing = [a for a in database.recent_alerts() if a["alert_type"] == "ITEM_MISSING"]
    assert len(missing) == 1
    assert missing[0]["item"] == "Keys"
    assert missing[0]["severity"] == "critical"
    assert missing[0]["evidence"]["frames_required"] == 3


def test_frames_are_logged(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Laptop", "Pen"])
    for _ in range(5):
        pipe.process_frame(blank_frame())

    stats = database.stats()
    assert stats["total_frames"] == 5
    assert stats["avg_object_count_last_hour"] == 2.0


def test_annotated_frame_is_produced(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Laptop"])
    pipe.process_frame(blank_frame())

    jpeg = pipe.latest_jpeg()
    assert jpeg is not None
    assert jpeg[:2] == b"\xff\xd8"  # JPEG magic number


def test_uncertain_detections_do_not_count_toward_clutter(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Laptop"], uncertain=["Pen"] * 10)
    result = pipe.process_frame(blank_frame())

    assert result.object_count == 1
    assert result.uncertain_count == 10
    assert result.clutter_level.value == "CLEAR"
    assert database.recent_alerts() == []


def test_status_reports_pipeline_state(pipeline):
    pipe, detector, database = pipeline
    detector.set_frame(["Keys"])
    pipe.process_frame(blank_frame())

    status = pipe.status()
    assert status["model_ready"] is True
    assert status["frames_processed"] == 1
    assert "Keys" in status["items"]
