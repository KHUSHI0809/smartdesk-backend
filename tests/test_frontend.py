"""
Tests for the dashboard being served correctly.

These do not test the JavaScript, only that the page is reachable, that the
endpoints it depends on exist, and that the warming-up state behaves (a
regression test for a bug where listing an essential item that never
appeared held the UI in a calibrating state forever).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.rules import DecisionEngine, ItemState


@pytest.fixture(scope="module")
def client():
    # Module scoped: the app's lifespan closes the shared database on exit,
    # so a per-test client would leave later tests with a closed connection.
    settings.camera_enabled = False
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_dashboard_is_served_at_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "SmartDesk" in response.text


def test_dashboard_calls_only_endpoints_that_exist(client):
    """Every path the page fetches must be a real route."""
    page = client.get("/").text
    for path in ["/status", "/alerts", "/stats", "/settings", "/health"]:
        assert path in page, f"dashboard no longer calls {path}"
        assert client.get(path).status_code == 200, f"{path} is broken"


def test_static_mount_works(client):
    assert client.get("/static/index.html").status_code == 200


# ---- warming-up regression ------------------------------------------


def test_warming_up_clears_once_the_buffer_fills():
    engine = DecisionEngine(
        essential_items=["Keys"],
        presence_frames_required=5,
        missing_frames_required=5,
        alert_cooldown_seconds=0,
    )
    for i in range(4):
        assert engine.evaluate(["Laptop"]).warming_up is True, f"frame {i}"
    assert engine.evaluate(["Laptop"]).warming_up is False


def test_an_item_never_seen_does_not_hold_the_ui_calibrating():
    """
    Regression: a user can list an essential item they never put on the
    desk. That item stays UNKNOWN on its own row, but the overall state
    must still resolve so the dashboard shows a real verdict.
    """
    engine = DecisionEngine(
        essential_items=["Keys", "Wallet"],
        presence_frames_required=5,
        missing_frames_required=5,
        alert_cooldown_seconds=0,
    )
    for _ in range(30):
        result = engine.evaluate(["Keys", "Laptop"])

    assert result.warming_up is False
    assert result.items["Keys"].state is ItemState.PRESENT
    assert result.items["Wallet"].state is ItemState.UNKNOWN
    assert result.alerts == []
