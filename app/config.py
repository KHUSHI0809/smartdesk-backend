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

    # ---- project 2: presence intervals -------------------------------
    # Debounce for interval logging, separate from the essential-item rule
    # because intervals cover all 22 classes and the detector flickers.
    interval_present_frames: int = field(
        default_factory=lambda: _env_int("SMARTDESK_INTERVAL_PRESENT_FRAMES", 3)
    )
    interval_absent_frames: int = field(
        default_factory=lambda: _env_int("SMARTDESK_INTERVAL_ABSENT_FRAMES", 5)
    )

    # ---- project 2: routine model ------------------------------------
    # The hour-of-day model is built in local time, so set this or "9am"
    # means 9am UTC. Inside Docker the default is almost never right.
    timezone_name: str = field(
        default_factory=lambda: _env_str("SMARTDESK_TIMEZONE", "UTC")
    )
    # An hour needs at least this much observed time to count at all; below
    # it the hour is treated as missing data rather than an empty desk.
    min_hour_coverage_seconds: float = field(
        default_factory=lambda: _env_float("SMARTDESK_MIN_HOUR_COVERAGE", 600.0)
    )
    # Share of an observed hour an item must be present for that hour to
    # count as "the item was there".
    presence_fraction: float = field(
        default_factory=lambda: _env_float("SMARTDESK_PRESENCE_FRACTION", 0.5)
    )
    # Observed day-hours behind a probability before it is called reliable.
    routine_min_samples: int = field(
        default_factory=lambda: _env_int("SMARTDESK_ROUTINE_MIN_SAMPLES", 5)
    )
    # Rebuild the model when the cache is older than this. No scheduler.
    routine_cache_seconds: float = field(
        default_factory=lambda: _env_float("SMARTDESK_ROUTINE_CACHE_SECONDS", 900.0)
    )

    # ---- project 2: deviation detection ------------------------------
    deviation_min_probability: float = field(
        default_factory=lambda: _env_float("SMARTDESK_DEVIATION_MIN_PROBABILITY", 0.7)
    )
    deviation_cooldown_seconds: float = field(
        default_factory=lambda: _env_float("SMARTDESK_DEVIATION_COOLDOWN", 10800.0)
    )
    deviation_check_interval: float = field(
        default_factory=lambda: _env_float("SMARTDESK_DEVIATION_CHECK_INTERVAL", 300.0)
    )

    # ---- project 2: embedding classifier (Hugging Face) --------------
    # Intent classification by sentence embedding rather than by asking a
    # generative model for JSON. About 90MB against several GB, and it picks
    # from a fixed set of intents so it cannot invent one.
    embeddings_enabled: bool = field(
        default_factory=lambda: _env_bool("SMARTDESK_EMBEDDINGS_ENABLED", True)
    )
    embeddings_model: str = field(
        default_factory=lambda: _env_str(
            "SMARTDESK_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    # Cosine similarity below this is treated as no match.
    embeddings_threshold: float = field(
        default_factory=lambda: _env_float("SMARTDESK_EMBEDDINGS_THRESHOLD", 0.45)
    )

    # ---- project 2: language model -----------------------------------
    # Ollama runs on the Jetson host, not in this container, so the container
    # needs host networking (--network host) for localhost to resolve to it.
    llm_enabled: bool = field(default_factory=lambda: _env_bool("SMARTDESK_LLM_ENABLED", True))
    ollama_host: str = field(
        default_factory=lambda: _env_str("SMARTDESK_OLLAMA_HOST", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: _env_str("SMARTDESK_OLLAMA_MODEL", "llama3.2:3b")
    )
    ollama_timeout: float = field(
        default_factory=lambda: _env_float("SMARTDESK_OLLAMA_TIMEOUT", 20.0)
    )
    # Below this, the system asks what was meant instead of guessing.
    intent_confidence_threshold: float = field(
        default_factory=lambda: _env_float("SMARTDESK_INTENT_CONFIDENCE", 0.6)
    )
    # A keyword match at or above this skips the model entirely, which keeps
    # the common questions fast on a device that is also running detection.
    keyword_shortcut_confidence: float = field(
        default_factory=lambda: _env_float("SMARTDESK_KEYWORD_SHORTCUT", 0.85)
    )
    # Let the model reword the templated answer. Off means templates only.
    llm_phrasing: bool = field(
        default_factory=lambda: _env_bool("SMARTDESK_LLM_PHRASING", True)
    )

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
            # project 2
            "timezone_name": self.timezone_name,
            "routine_min_samples": self.routine_min_samples,
            "presence_fraction": self.presence_fraction,
            "deviation_min_probability": self.deviation_min_probability,
            "llm_enabled": self.llm_enabled,
            "ollama_model": self.ollama_model,
            "embeddings_enabled": self.embeddings_enabled,
            "embeddings_model": self.embeddings_model,
            "intent_confidence_threshold": self.intent_confidence_threshold,
            "llm_phrasing": self.llm_phrasing,
        }


settings = Settings()
