"""
The camera worker.

A background thread that owns the capture device, runs inference on a fixed
interval, feeds the decision engine, persists the result, and keeps the most
recent annotated frame in memory for the dashboard to fetch.

The thread is deliberately the only place that touches the camera, so the
HTTP layer stays non-blocking.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .config import Settings
from .database import Database
from .detector import Detection, Detector
from .notifier import EmailNotifier
from .rules import DecisionEngine, DecisionResult

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        detector: Detector,
        engine: DecisionEngine,
        database: Database,
        notifier: EmailNotifier,
        interval_tracker=None,
        deviation_detector=None,
    ) -> None:
        self.interval_tracker = interval_tracker
        self.deviation_detector = deviation_detector
        self.settings = settings
        self.detector = detector
        self.engine = engine
        self.database = database
        self.notifier = notifier

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._latest_jpeg: Optional[bytes] = None
        self._latest_result: Optional[DecisionResult] = None
        self._latest_detections: List[Detection] = []
        self._camera_ok = False
        self._camera_error: Optional[str] = None
        self._frames_processed = 0

    # ---- lifecycle ---------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="smartdesk-camera")
        self._thread.start()
        logger.info("Camera worker started")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        # Close any interval still open, so a clean shutdown does not leave
        # an item looking present forever.
        if self.interval_tracker is not None:
            try:
                self.interval_tracker.flush(time.time())
            except Exception:  # noqa: BLE001 - shutdown must not raise
                logger.exception("Failed to flush open intervals")
        logger.info("Camera worker stopped")

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ---- main loop ---------------------------------------------------

    def _run(self) -> None:
        import cv2

        capture = cv2.VideoCapture(self.settings.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)

        if not capture.isOpened():
            self._camera_error = (
                f"Could not open camera index {self.settings.camera_index}. "
                f"Check the USB connection and that the container was started "
                f"with --device /dev/video0."
            )
            self._camera_ok = False
            logger.error(self._camera_error)
            return

        self._camera_ok = True
        self._camera_error = None
        logger.info("Camera %s opened", self.settings.camera_index)

        try:
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    logger.warning("Dropped frame from camera")
                    time.sleep(0.1)
                    continue

                self.process_frame(frame)
                time.sleep(self.settings.inference_interval)
        finally:
            capture.release()
            self._camera_ok = False

    # ---- one frame ---------------------------------------------------

    def process_frame(self, frame: np.ndarray, persist: bool = True) -> DecisionResult:
        """Detect, decide, persist, notify. Also used by POST /analyze."""
        import cv2

        now = time.time()
        confident, uncertain = self.detector.predict(frame)
        result = self.engine.evaluate(
            labels=[d.label for d in confident],
            uncertain_labels=[d.label for d in uncertain],
        )

        annotated = self.detector.annotate(frame, confident, uncertain)
        annotated = self._draw_status_banner(annotated, result)
        ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        with self._lock:
            if ok:
                self._latest_jpeg = buffer.tobytes()
            self._latest_result = result
            self._latest_detections = confident
            self._frames_processed += 1

        if persist:
            self.database.record_frame(
                object_count=result.object_count,
                uncertain_count=result.uncertain_count,
                clutter_level=result.clutter_level.value,
                detections=[d.to_dict() for d in confident],
                inference_ms=self.detector.last_inference_ms,
                epoch=now,
            )

            # Project 2: presence intervals feed the routine model and every
            # recall question. Tracked for all classes, not just essentials.
            if self.interval_tracker is not None:
                self.interval_tracker.update(
                    [(d.label, d.confidence) for d in confident], now
                )

            # Project 2: the learned deviation check. Called every frame but
            # throttled inside, so the expensive part runs every few minutes.
            if self.deviation_detector is not None:
                for deviation in self.deviation_detector.maybe_check(
                    self.engine.essential_items, now
                ):
                    self.notifier.send_async(
                        subject="SmartDesk: unusual for this time of day",
                        body=deviation.message,
                    )

            for alert in result.alerts:
                alert_id = self.database.record_alert(
                    alert_type=alert.alert_type.value,
                    severity=alert.severity,
                    message=alert.message,
                    item=alert.item,
                    object_count=alert.object_count,
                    evidence=alert.evidence,
                    epoch=now,
                )
                if alert.severity == "critical":
                    self.notifier.send_async(
                        subject=f"SmartDesk alert: {alert.alert_type.value}",
                        body=(
                            f"{alert.message}\n\n"
                            f"Workspace objects detected: {result.object_count}\n"
                            f"Clutter level: {result.clutter_level.value}\n"
                            f"Evidence: {alert.evidence}\n"
                        ),
                        on_success=lambda aid=alert_id: self.database.mark_email_sent(aid),
                    )

        return result

    @staticmethod
    def _draw_status_banner(frame: np.ndarray, result: DecisionResult) -> np.ndarray:
        """Burn the current decision into the frame so the demo reads clearly."""
        import cv2

        colors = {
            "CLEAR": (0, 160, 0),
            "CLUTTERED": (0, 180, 230),
            "OVERLOADED": (0, 0, 220),
        }
        color = colors.get(result.clutter_level.value, (120, 120, 120))

        missing = [n for n, s in result.items.items() if s.state.value == "MISSING"]
        if missing:
            color = (0, 0, 220)
            text = f"MISSING: {', '.join(missing)}"
        elif result.warming_up:
            color = (120, 120, 120)  # neutral: no verdict yet, so don't imply one
            text = f"CALIBRATING  |  {result.object_count} objects"
        else:
            text = f"{result.clutter_level.value}  |  {result.object_count} objects"

        height, width = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (width, 42), color, -1)
        cv2.putText(
            frame, text, (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return frame

    # ---- accessors for the API ---------------------------------------

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def latest_result(self) -> Optional[DecisionResult]:
        with self._lock:
            return self._latest_result

    def status(self) -> Dict[str, Any]:
        with self._lock:
            result = self._latest_result
            frames = self._frames_processed
        payload: Dict[str, Any] = {
            "camera_running": self.running,
            "camera_ok": self._camera_ok,
            "camera_error": self._camera_error,
            "model_ready": self.detector.ready,
            "model_error": self.detector.load_error,
            "frames_processed": frames,
            "last_inference_ms": self.detector.last_inference_ms,
        }
        payload.update(self.engine.snapshot())
        if result is not None:
            payload["latest"] = result.to_dict()
        return payload
