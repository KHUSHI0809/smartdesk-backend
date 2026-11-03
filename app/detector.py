"""
YOLOv8 wrapper.

Loads either a PyTorch checkpoint (.pt) or a TensorRT engine (.engine). The
same class is used on a laptop and on the Jetson; only SMARTDESK_MODEL_PATH
and SMARTDESK_DEVICE change.

If the weights file is missing the detector starts in a "not ready" state
rather than crashing, so the API can boot and report the problem through
/health while the model is still training.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        d["confidence"] = round(self.confidence, 4)
        return d


class Detector:
    """Thin, testable wrapper around ultralytics YOLO."""

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        review_threshold: float = 0.3,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.review_threshold = review_threshold
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self.ready = False
        self.load_error: Optional[str] = None
        self.class_names: List[str] = []
        self.last_inference_ms: Optional[float] = None

    # ---- lifecycle ---------------------------------------------------

    def load(self) -> bool:
        """Load the model. Returns True on success, False with load_error set."""
        path = Path(self.model_path)
        if not path.exists():
            self.load_error = (
                f"Model file not found at {path}. Train a model first "
                f"(see train/train.py) or set SMARTDESK_MODEL_PATH."
            )
            logger.warning(self.load_error)
            return False

        try:
            from ultralytics import YOLO  # imported lazily: heavy dependency
        except ImportError as exc:
            self.load_error = f"ultralytics is not installed: {exc}"
            logger.warning(self.load_error)
            return False

        try:
            self._model = YOLO(str(path))
            names = getattr(self._model, "names", {}) or {}
            if isinstance(names, dict):
                self.class_names = [names[k] for k in sorted(names)]
            else:
                self.class_names = list(names)
            self.ready = True
            self.load_error = None
            logger.info(
                "Loaded model %s on %s with %d classes",
                path.name, self.device, len(self.class_names),
            )
            return True
        except Exception as exc:  # noqa: BLE001 - surface any load failure via /health
            self.load_error = f"Failed to load model: {exc}"
            logger.exception("Model load failed")
            return False

    # ---- inference ---------------------------------------------------

    def predict(self, frame: np.ndarray) -> Tuple[List[Detection], List[Detection]]:
        """
        Run detection on one BGR frame.

        Returns (confident, uncertain):
          confident - confidence >= confidence_threshold, these drive decisions
          uncertain - review_threshold <= confidence < confidence_threshold,
                      reported to the user but never acted on
        """
        if not self.ready or self._model is None:
            return [], []

        start = time.perf_counter()
        results = self._model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.review_threshold,  # pull in the uncertain band too
            device=self.device,
            verbose=False,
        )
        self.last_inference_ms = (time.perf_counter() - start) * 1000.0

        confident: List[Detection] = []
        uncertain: List[Detection] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = result.names if hasattr(result, "names") else {}
            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                xyxy = box.xyxy[0].tolist()
                det = Detection(
                    label=label,
                    confidence=conf,
                    bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                )
                if conf >= self.confidence_threshold:
                    confident.append(det)
                else:
                    uncertain.append(det)

        return confident, uncertain

    # ---- drawing -----------------------------------------------------

    @staticmethod
    def annotate(
        frame: np.ndarray,
        confident: List[Detection],
        uncertain: Optional[List[Detection]] = None,
    ) -> np.ndarray:
        """Draw boxes on a copy of the frame. Confident green, uncertain grey."""
        import cv2

        canvas = frame.copy()

        for det in uncertain or []:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 150, 150), 1)
            cv2.putText(
                canvas, f"? {det.label} {det.confidence:.2f}", (x1, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA,
            )

        for det in confident:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
            label = f"{det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, y1), (0, 200, 0), -1)
            cv2.putText(
                canvas, label, (x1 + 3, max(y1 - 5, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
            )

        return canvas
