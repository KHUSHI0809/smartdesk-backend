"""
The daily digest, the MJPEG stream, and the embedding layer's wiring.

The digest is assembled from the routine model and the query catalog rather
than analysing anything itself, so these tests mostly check that it reports
what those components say and stays quiet when there is nothing to report.

The embedding tests use a stub rather than downloading a model: what needs
proving is that the layer is consulted in the right order, that its answer
is used when it beats the keyword guess, and that its absence changes
nothing. Whether all-MiniLM-L6-v2 classifies well is a question for
scripts/evaluate.py, not a unit test.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest

from app.database import Database
from app.digest import DigestBuilder
from app.nlu import QuestionUnderstander
from app.queries import Intent, QueryCatalog
from app.routines import RoutineModel

HOUR = 3600.0
NOW = 1_800_000_000.0


@pytest.fixture
def db():
    tmp = tempfile.mkdtemp()
    database = Database(str(Path(tmp) / "t.db"))
    yield database
    database.close()


@pytest.fixture
def builder(db):
    routines = RoutineModel(
        db, timezone_name="UTC", frame_interval=1.0,
        min_coverage_seconds=600.0, min_samples=3, cache_seconds=0.0,
    )
    catalog = QueryCatalog(db, routines)
    return DigestBuilder(db, routines, catalog, essential_items=["Keys", "Wallet"])


def watch(db, start, seconds=7200, step=1.0):
    t = start
    while t < start + seconds:
        db.record_frame(2, 0, "CLEAR", [], epoch=t)
        t += step


# ---- the digest ------------------------------------------------------


def test_quiet_day_says_so(builder):
    result = builder.build(now=NOW)
    assert "nothing worth summarising" in result["summary"]


def test_digest_reports_what_was_on_the_desk(db, builder):
    midnight = (NOW // 86400) * 86400
    watch(db, midnight + 9 * HOUR, seconds=4 * HOUR)
    interval_id = db.open_interval("Laptop", midnight + 9 * HOUR, 0.9)
    db.close_interval(interval_id, midnight + 12 * HOUR)

    result = builder.build(now=midnight + 13 * HOUR)
    assert result["items"]
    assert result["items"][0]["item"] == "Laptop"
    assert "laptop" in result["summary"].lower()


def test_digest_ranks_items_by_time_present(db, builder):
    midnight = (NOW // 86400) * 86400
    watch(db, midnight + 9 * HOUR, seconds=5 * HOUR)

    short = db.open_interval("Keys", midnight + 9 * HOUR, 0.9)
    db.close_interval(short, midnight + 9 * HOUR + 600)
    long = db.open_interval("Laptop", midnight + 9 * HOUR, 0.9)
    db.close_interval(long, midnight + 13 * HOUR)

    result = builder.build(now=midnight + 14 * HOUR)
    assert [i["item"] for i in result["items"]][:2] == ["Laptop", "Keys"]


def test_digest_mentions_forgotten_essentials(db, builder):
    midnight = (NOW // 86400) * 86400
    watch(db, midnight + 9 * HOUR, seconds=3 * HOUR)
    db.record_alert("ITEM_MISSING", "critical", "Don't forget your Keys.",
                    item="Keys", epoch=midnight + 10 * HOUR)

    result = builder.build(now=midnight + 12 * HOUR)
    assert result["forgotten"] == [{"item": "Keys", "times": 1}]
    assert "left without your keys" in result["summary"].lower()


def test_digest_does_not_count_yesterdays_intervals(db, builder):
    midnight = (NOW // 86400) * 86400
    yesterday = db.open_interval("Laptop", midnight - 10 * HOUR, 0.9)
    db.close_interval(yesterday, midnight - 2 * HOUR)
    watch(db, midnight + 9 * HOUR, seconds=2 * HOUR)

    result = builder.build(now=midnight + 11 * HOUR)
    assert result["items"] == [], "yesterday's presence is not today's"


def test_digest_counts_only_today_from_a_spanning_interval(db, builder):
    """An interval that began last night contributes only its part of today."""
    midnight = (NOW // 86400) * 86400
    watch(db, midnight, seconds=12 * HOUR)
    spanning = db.open_interval("Laptop", midnight - 3 * HOUR, 0.9)
    db.close_interval(spanning, midnight + 2 * HOUR)

    result = builder.build(now=midnight + 12 * HOUR)
    assert result["items"][0]["seconds"] == pytest.approx(2 * HOUR)


def test_digest_agrees_with_the_clutter_query(db, builder):
    """
    The digest reads the same component /ask does, so the two can never
    disagree about the same day.
    """
    midnight = (NOW // 86400) * 86400
    for i in range(600):
        db.record_frame(5, 0, "CLEAR", [], epoch=midnight + 9 * HOUR + i)

    now = midnight + 10 * HOUR
    digest = builder.build(now=now)
    direct = builder.catalog.clutter_summary(days=1, now=now)
    assert digest["clutter"]["avg_objects"] == direct.data["avg_objects"]


# ---- the embedding layer's wiring -----------------------------------


class StubEmbedder:
    """Stands in for the Hugging Face model without downloading it."""

    def __init__(self, intent=None, score=0.0):
        self.intent = intent
        self.score = score
        self.calls = 0

    def classify(self, text):
        self.calls += 1
        return self.intent, self.score


def test_confident_keywords_never_reach_the_embedder():
    stub = StubEmbedder(Intent.CLUTTER_SUMMARY, 0.99)
    understander = QuestionUnderstander(
        client=None, use_llm=False, embedder=stub, keyword_shortcut=0.85
    )
    result = understander.understand("when did I last have my keys", ["Keys"])
    assert result.source == "keywords"
    assert stub.calls == 0, "a clear question should not load a model"


def test_embedder_rescues_a_phrasing_keywords_missed():
    stub = StubEmbedder(Intent.CLUTTER_SUMMARY, 0.81)
    understander = QuestionUnderstander(
        client=None, use_llm=False, embedder=stub, keyword_shortcut=0.99
    )
    result = understander.understand("whats the state of my workspace", ["Keys"])
    assert result.source == "embeddings"
    assert result.intent is Intent.CLUTTER_SUMMARY


def test_weak_embedding_does_not_beat_a_keyword_match():
    stub = StubEmbedder(Intent.UNUSUAL_TODAY, 0.30)
    understander = QuestionUnderstander(
        client=None, use_llm=False, embedder=stub, keyword_shortcut=0.99
    )
    result = understander.understand("how cluttered is my desk", ["Keys"])
    assert result.intent is Intent.CLUTTER_SUMMARY
    assert result.source == "keywords"


def test_embedder_absent_changes_nothing():
    understander = QuestionUnderstander(client=None, use_llm=False, embedder=None)
    result = understander.understand("where is my wallet", ["Wallet"])
    assert result.intent is Intent.LAST_SEEN
    assert result.item == "Wallet"


def test_item_intent_without_an_item_is_never_answerable():
    """
    The embedder classifies the question, not the item. An intent that needs
    one and has none must not come back confident enough to answer, whatever
    the similarity was, so the system asks instead of guessing which item.

    Both layers downgrade it independently here, which is the point: the
    guard does not depend on which one happened to win.
    """
    DEFAULT_THRESHOLD = 0.6

    stub = StubEmbedder(Intent.LAST_SEEN, 0.95)
    understander = QuestionUnderstander(
        client=None, use_llm=False, embedder=stub, keyword_shortcut=0.99
    )
    result = understander.understand("when did I last see it", [])
    assert result.confidence < DEFAULT_THRESHOLD

    # And with no embedder at all, still not answerable.
    plain = QuestionUnderstander(client=None, use_llm=False, embedder=None)
    assert plain.understand("when did I last see it", []).confidence < DEFAULT_THRESHOLD
