"""
Central configuration for the SmartDesk backend.

Every value can be overridden with an environment variable, so the same code
runs on a laptop (CPU, webcam) and on the Jetson Orin (CUDA, TensorRT engine)
without editing source. See .env.example for the full list.

A few fields are also editable at runtime through PUT /settings so the
dashboard can change thresholds without a restart.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def _env_str(key: str, default: str) -> str:
    value = os.environ.get(key)
    return value if value not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ[key])
    except (KeyError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ[key])
    except (KeyError, ValueError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(key: str, default: List[str]) -> List[str]:
    raw = os.environ.get(key)
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    """Runtime settings for the whole backend."""

    # ---- model -------------------------------------------------------
    # Point this at runs/detect/smartdesk/weights/best.pt after training,
    # or at the exported .engine file on the Jetson.
    model_path: str = field(
        default_factory=lambda: _env_str("SMARTDESK_MODEL_PATH", "models/best.pt")
    )
    # Detections at or above this confidence are acted on.
    confidence_threshold: float = field(
        default_factory=lambda: _env_float("SMARTDESK_CONFIDENCE", 0.50)
    )
    # Detections between review_threshold and confidence_threshold are
    # reported as "uncertain" but never trigger a rule. This is how the
    # system handles ambiguous evidence instead of guessing.
    review_threshold: float = field(
        default_factory=lambda: _env_float("SMARTDESK_REVIEW_CONFIDENCE", 0.30)
    )
    imgsz: int = field(default_factory=lambda: _env_int("SMARTDESK_IMGSZ", 640))
    device: str = field(default_factory=lambda: _env_str("SMARTDESK_DEVICE", "cpu"))

    # ---- camera ------------------------------------------------------
    camera_index: int = field(default_factory=lambda: _env_int("SMARTDESK_CAMERA_INDEX", 0))
    camera_width: int = field(default_factory=lambda: _env_int("SMARTDESK_CAMERA_WIDTH", 1280))
    camera_height: int = field(default_factory=lambda: _env_int("SMARTDESK_CAMERA_HEIGHT", 720))
    # Seconds between inference passes. 0.2 = roughly 5 decisions per second,
    # which is plenty for a desk and leaves GPU headroom.
    inference_interval: float = field(
        default_factory=lambda: _env_float("SMARTDESK_INFERENCE_INTERVAL", 0.2)
    )
    camera_enabled: bool = field(
        default_factory=lambda: _env_bool("SMARTDESK_CAMERA_ENABLED", True)
    )

    # ---- decision rule 1: clutter ------------------------------------
    clutter_warning_threshold: int = field(
        default_factory=lambda: _env_int("SMARTDESK_CLUTTER_WARNING", 8)
    )
    clutter_alert_threshold: int = field(
        default_factory=lambda: _env_int("SMARTDESK_CLUTTER_ALERT", 11)
    )

    # ---- decision rule 2: missing essential item ---------------------
    essential_items: List[str] = field(
        default_factory=lambda: _env_list(
            "SMARTDESK_ESSENTIAL_ITEMS", ["Keys", "Mobile phone", "Wallet"]
        )
    )
    # How many frames the rolling buffer holds.
    buffer_size: int = field(default_factory=lambda: _env_int("SMARTDESK_BUFFER_SIZE", 30))
    # An item must be seen this many frames in a row before the system is
    # willing to claim it is "on the desk". Until then its state is UNKNOWN.
    presence_frames_required: int = field(
        default_factory=lambda: _env_int("SMARTDESK_PRESENCE_FRAMES", 5)
    )
    # An established item must then be absent this many frames in a row
    # before a MISSING alert fires. This is what rejects a hand sweeping
    # across the desk or a one-frame detection drop.
    missing_frames_required: int = field(
        default_factory=lambda: _env_int("SMARTDESK_MISSING_FRAMES", 5)
    )
    # Minimum seconds between two alerts of the same kind, so one event
    # does not spam the log or the inbox.
    alert_cooldown_seconds: int = field(
        default_factory=lambda: _env_int("SMARTDESK_ALERT_COOLDOWN", 60)
    )

    # ---- email -------------------------------------------------------
    email_enabled: bool = field(default_factory=lambda: _env_bool("SMARTDESK_EMAIL_ENABLED", False))
    smtp_host: str = field(default_factory=lambda: _env_str("SMARTDESK_SMTP_HOST", "smtp.gmail.com"))
    smtp_port: int = field(default_factory=lambda: _env_int("SMARTDESK_SMTP_PORT", 587))
    smtp_user: str = field(default_factory=lambda: _env_str("SMARTDESK_SMTP_USER", ""))
    smtp_password: str = field(default_factory=lambda: _env_str("SMARTDESK_SMTP_PASSWORD", ""))
    email_from: str = field(default_factory=lambda: _env_str("SMARTDESK_EMAIL_FROM", ""))
    email_to: str = field(default_factory=lambda: _env_str("SMARTDESK_EMAIL_TO", ""))

    # ---- storage -----------------------------------------------------
    db_path: str = field(
        default_factory=lambda: _env_str("SMARTDESK_DB_PATH", str(DATA_DIR / "smartdesk.db"))
    )

    # ---- server ------------------------------------------------------
    host: str = field(default_factory=lambda: _env_str("SMARTDESK_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("SMARTDESK_PORT", 8000))

    def public_dict(self) -> dict:
        """Settings safe to expose over the API (no SMTP password)."""
        return {
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "review_threshold": self.review_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "camera_index": self.camera_index,
            "inference_interval": self.inference_interval,
            "clutter_warning_threshold": self.clutter_warning_threshold,
            "clutter_alert_threshold": self.clutter_alert_threshold,
            "essential_items": self.essential_items,
            "buffer_size": self.buffer_size,
            "presence_frames_required": self.presence_frames_required,
            "missing_frames_required": self.missing_frames_required,
            "alert_cooldown_seconds": self.alert_cooldown_seconds,
            "email_enabled": self.email_enabled,
            "email_to": self.email_to,
        }


settings = Settings()
