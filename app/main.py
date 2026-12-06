"""
SmartDesk backend API.

FastAPI service that the Week 3 dashboard will talk to. Run it with:

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Interactive docs are at http://<jetson-ip>:8000/docs once it is running.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import BASE_DIR

from .answers import phrase
from .config import settings
from .database import Database
from .detector import Detector
from .deviation import DeviationDetector
from .intervals import IntervalTracker
from .notifier import EmailNotifier
from .nlu import OllamaClient, QuestionUnderstander, clarification
from .pipeline import Pipeline
from .queries import INTENT_EXAMPLES, Intent, QueryCatalog
from .routines import RoutineModel
from .rules import DecisionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
)
logger = logging.getLogger("smartdesk")

# ---- object graph ----------------------------------------------------

database = Database(settings.db_path)

detector = Detector(
    model_path=settings.model_path,
    confidence_threshold=settings.confidence_threshold,
    review_threshold=settings.review_threshold,
    imgsz=settings.imgsz,
    device=settings.device,
)

engine = DecisionEngine(
    essential_items=settings.essential_items,
    clutter_warning_threshold=settings.clutter_warning_threshold,
    clutter_alert_threshold=settings.clutter_alert_threshold,
    buffer_size=settings.buffer_size,
    presence_frames_required=settings.presence_frames_required,
    missing_frames_required=settings.missing_frames_required,
    alert_cooldown_seconds=settings.alert_cooldown_seconds,
)

notifier = EmailNotifier(
    host=settings.smtp_host,
    port=settings.smtp_port,
    user=settings.smtp_user,
    password=settings.smtp_password,
    sender=settings.email_from,
    recipient=settings.email_to,
    enabled=settings.email_enabled,
)

# ---- project 2 ------------------------------------------------------

interval_tracker = IntervalTracker(
    database=database,
    present_frames=settings.interval_present_frames,
    absent_frames=settings.interval_absent_frames,
)

routines = RoutineModel(
    database=database,
    timezone_name=settings.timezone_name,
    frame_interval=settings.inference_interval,
    min_coverage_seconds=settings.min_hour_coverage_seconds,
    presence_fraction=settings.presence_fraction,
    min_samples=settings.routine_min_samples,
    cache_seconds=settings.routine_cache_seconds,
)

deviation_detector = DeviationDetector(
    database=database,
    routine_model=routines,
    min_probability=settings.deviation_min_probability,
    min_samples=settings.routine_min_samples,
    cooldown_seconds=settings.deviation_cooldown_seconds,
    min_hour_coverage=settings.min_hour_coverage_seconds,
    check_interval=settings.deviation_check_interval,
)

ollama = OllamaClient(
    host=settings.ollama_host,
    model=settings.ollama_model,
    timeout=settings.ollama_timeout,
)

understander = QuestionUnderstander(
    client=ollama,
    keyword_shortcut=settings.keyword_shortcut_confidence,
    use_llm=settings.llm_enabled,
)

catalog = QueryCatalog(database=database, routine_model=routines)

pipeline = Pipeline(
    settings=settings,
    detector=detector,
    engine=engine,
    database=database,
    notifier=notifier,
    interval_tracker=interval_tracker,
    deviation_detector=deviation_detector,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting SmartDesk backend")
    detector.load()
    # Close intervals left open by a crash or power cut before new frames
    # arrive, otherwise an item stays "present" across the gap.
    interval_tracker.recover()
    if settings.camera_enabled:
        pipeline.start()
    else:
        logger.info("Camera disabled (SMARTDESK_CAMERA_ENABLED=false); upload mode only")
    yield
    pipeline.stop()
    database.close()
    logger.info("SmartDesk backend stopped")


app = FastAPI(
    title="SmartDesk API",
    description=(
        "Workspace awareness backend for NVIDIA Jetson Orin. Detects desk "
        "objects, scores clutter, and alerts when an essential item goes missing."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# The dashboard runs on the laptop and the API on the Jetson, so they are
# always cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- schemas ---------------------------------------------------------


class SettingsPatch(BaseModel):
    clutter_warning_threshold: Optional[int] = Field(default=None, ge=1, le=100)
    clutter_alert_threshold: Optional[int] = Field(default=None, ge=1, le=100)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    essential_items: Optional[List[str]] = None
    missing_frames_required: Optional[int] = Field(default=None, ge=1, le=120)
    presence_frames_required: Optional[int] = Field(default=None, ge=1, le=120)
    alert_cooldown_seconds: Optional[int] = Field(default=None, ge=0, le=3600)
    email_enabled: Optional[bool] = None


class TestEmailRequest(BaseModel):
    subject: str = "SmartDesk test notification"
    body: str = "If you are reading this, SMTP is configured correctly."


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


# ---- endpoints -------------------------------------------------------


@app.get("/health", tags=["system"])
def health() -> Dict[str, Any]:
    """Liveness plus whether the model and camera actually came up."""
    healthy = detector.ready and (pipeline.running or not settings.camera_enabled)
    return {
        "status": "ok" if healthy else "degraded",
        "model_ready": detector.ready,
        "model_error": detector.load_error,
        "model_path": settings.model_path,
        "device": settings.device,
        "camera_enabled": settings.camera_enabled,
        "camera_running": pipeline.running,
        "classes": detector.class_names,
    }


@app.get("/status", tags=["detection"])
def status() -> Dict[str, Any]:
    """Current decision state: clutter level, object count, item states."""
    return pipeline.status()


@app.get("/frame", tags=["detection"])
def frame() -> Response:
    """Most recent annotated frame as JPEG."""
    jpeg = pipeline.latest_jpeg()
    if jpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No frame available yet. Is the camera running? Check /health.",
        )
    return Response(content=jpeg, media_type="image/jpeg")


@app.post("/analyze", tags=["detection"])
async def analyze(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Run detection and the decision rules against an uploaded still image.

    Note this shares the rolling buffer with the live camera, so uploading a
    sequence of images works for replaying a scenario without a camera
    attached (useful for testing the missing-item rule).
    """
    import cv2

    if not detector.ready:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {detector.load_error}",
        )

    payload = await file.read()
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode that image.")

    result = pipeline.process_frame(image)
    return result.to_dict()


@app.get("/alerts", tags=["alerts"])
def alerts(limit: int = Query(default=50, ge=1, le=500)) -> Dict[str, Any]:
    """Alert history, newest first. This is the dashboard's audit trail."""
    return {"alerts": database.recent_alerts(limit=limit)}


@app.get("/stats", tags=["alerts"])
def stats() -> Dict[str, Any]:
    """Summary counts for the dashboard statistics panel."""
    return database.stats()


@app.get("/settings", tags=["settings"])
def get_settings() -> Dict[str, Any]:
    return settings.public_dict()


@app.put("/settings", tags=["settings"])
def update_settings(patch: SettingsPatch) -> Dict[str, Any]:
    """Change thresholds and the essential-items list without a restart."""
    data = patch.model_dump(exclude_none=True)

    if "clutter_warning_threshold" in data:
        settings.clutter_warning_threshold = data["clutter_warning_threshold"]
        engine.clutter_warning_threshold = data["clutter_warning_threshold"]
    if "clutter_alert_threshold" in data:
        settings.clutter_alert_threshold = data["clutter_alert_threshold"]
        engine.clutter_alert_threshold = data["clutter_alert_threshold"]
    if engine.clutter_alert_threshold < engine.clutter_warning_threshold:
        raise HTTPException(
            status_code=400,
            detail="clutter_alert_threshold must be >= clutter_warning_threshold",
        )

    if "confidence_threshold" in data:
        settings.confidence_threshold = data["confidence_threshold"]
        detector.confidence_threshold = data["confidence_threshold"]
    if "essential_items" in data:
        settings.essential_items = data["essential_items"]
        engine.set_essential_items(data["essential_items"])
    if "missing_frames_required" in data:
        settings.missing_frames_required = data["missing_frames_required"]
        engine.missing_frames_required = data["missing_frames_required"]
    if "presence_frames_required" in data:
        settings.presence_frames_required = data["presence_frames_required"]
        engine.presence_frames_required = data["presence_frames_required"]
    if "alert_cooldown_seconds" in data:
        settings.alert_cooldown_seconds = data["alert_cooldown_seconds"]
        engine.alert_cooldown_seconds = data["alert_cooldown_seconds"]
    if "email_enabled" in data:
        settings.email_enabled = data["email_enabled"]
        notifier.enabled = data["email_enabled"]

    return settings.public_dict()


@app.post("/engine/reset", tags=["settings"])
def reset_engine() -> Dict[str, str]:
    """Clear the rolling buffer and item states. Handy between demo runs."""
    engine.reset()
    return {"status": "reset"}


@app.post("/notifications/test", tags=["settings"])
def test_email(request: TestEmailRequest) -> JSONResponse:
    """Send a test email so SMTP can be verified before the demo."""
    if not notifier.configured:
        return JSONResponse(
            status_code=400,
            content={
                "sent": False,
                "error": "SMTP is not fully configured. See .env.example.",
            },
        )
    sent = notifier.send_sync(request.subject, request.body)
    return JSONResponse(
        status_code=200 if sent else 502,
        content={"sent": sent, "error": notifier.last_error},
    )


# ---- project 2: recall and routines ----------------------------------


@app.post("/ask", tags=["recall"])
def ask(request: AskRequest) -> Dict[str, Any]:
    """
    Answer a question about what the system has seen.

    The language model classifies the question; it never writes a query. If
    it is unreachable the keyword matcher's answer stands, and if neither is
    confident enough the system says what it can answer instead of guessing.
    """
    known = database.known_items() or detector.class_names
    understood = understander.understand(request.question, known)

    if (
        understood.intent is None
        or understood.confidence < settings.intent_confidence_threshold
    ):
        return {
            "understood": understood.to_dict(),
            "answered": False,
            "clarification": clarification(known),
        }

    result = catalog.run(
        intent=understood.intent,
        item=understood.item,
        period_days=understood.period_days,
    )
    spoken = phrase(result, client=ollama, use_llm=settings.llm_phrasing)

    return {
        "understood": understood.to_dict(),
        "answered": True,
        "answer": spoken["answer"],
        "phrasing": spoken["phrasing"],
        "template_answer": spoken["template"],
        "result": result.to_dict(),
    }


@app.get("/ask/examples", tags=["recall"])
def ask_examples() -> Dict[str, Any]:
    """What the system can be asked, for the chat panel's empty state."""
    return {
        "examples": list(INTENT_EXAMPLES.values()),
        "intents": {i.value: INTENT_EXAMPLES[i] for i in Intent},
        "known_items": database.known_items(),
    }


@app.get("/routine", tags=["routine"])
def routine() -> Dict[str, Any]:
    """The learned hour-of-day profile for every observed item."""
    return routines.summary()


@app.get("/routine/{item}", tags=["routine"])
def routine_for(item: str) -> Dict[str, Any]:
    """One item's learned profile, with today drawn against it."""
    patterns = routines.for_item(item)
    if not patterns:
        raise HTTPException(
            status_code=404,
            detail=f"No observations recorded for {item!r}.",
        )
    return {
        "item": item,
        "hours": [p.to_dict() for p in patterns],
        "today": routines.today_fractions(item),
        "current_hour": routines.local_hour_now(),
        "coverage": routines.coverage(),
    }


@app.post("/routine/rebuild", tags=["routine"])
def rebuild_routine() -> Dict[str, Any]:
    """Force a rebuild rather than waiting for the cache to go stale."""
    routines.build()
    return {"rebuilt": True, "coverage": routines.coverage()}


@app.get("/anomalies", tags=["routine"])
def anomalies(limit: int = Query(default=50, ge=1, le=500)) -> Dict[str, Any]:
    """Routine deviations, kept separate from the threshold alerts."""
    return {"anomalies": database.recent_anomalies(limit=limit)}


@app.get("/intervals/{item}", tags=["recall"])
def intervals(item: str, days: int = Query(default=7, ge=1, le=365)) -> Dict[str, Any]:
    """Raw presence intervals, the evidence behind the recall answers."""
    import time as _time
    since = _time.time() - days * 86400
    return {
        "item": item,
        "days": days,
        "intervals": database.intervals_for_item(item, since_epoch=since),
    }


@app.get("/llm/status", tags=["system"])
def llm_status() -> Dict[str, Any]:
    """Whether the language model is reachable, and what happens if not."""
    reachable = ollama.available() if settings.llm_enabled else False
    return {
        "enabled": settings.llm_enabled,
        "reachable": reachable,
        "host": settings.ollama_host,
        "model": settings.ollama_model,
        "last_error": ollama.last_error,
        "fallback": (
            "Keyword matching and templated answers are used when the model "
            "is unavailable, so recall keeps working."
        ),
    }


# ---- dashboard --------------------------------------------------------
#
# The frontend is a single static page served by this same service. Serving
# it from the backend rather than a separate dev server means the dashboard
# is same-origin with the API (no CORS to configure at demo time) and ships
# inside the same Docker image, so there is one thing to start on the Jetson.

STATIC_DIR = BASE_DIR / "static"

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

else:  # pragma: no cover - only hit if the static folder is missing
    @app.get("/", include_in_schema=False)
    def dashboard_missing() -> Dict[str, str]:
        return {
            "detail": "Dashboard not found. Expected static/index.html.",
            "api_docs": "/docs",
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
