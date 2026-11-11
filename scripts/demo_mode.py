"""
Run the whole system with a simulated desk. No camera, no GPU, no weights.

    python3 scripts/demo_mode.py

Then open http://localhost:8000

This replaces the detector with one that plays a scripted scenario, so the
dashboard, the decision rules, the database and the alert log all behave
exactly as they would on the Jetson. Use it to build and test the frontend
before the hardware is set up, and keep it as a fallback if the camera
misbehaves during a live demo.

The scenario loops:
    1. Clear desk            laptop, mouse, keyboard
    2. Filling up            pens, bottle, notes added
    3. Cluttered             crosses the warning threshold
    4. Keys arrive           establishes them as present
    5. Keys taken            the missing-item rule fires
    6. Tidied                back to clear
"""

from __future__ import annotations

import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.detector import Detection  # noqa: E402


# Each stage: (label, seconds, objects on the desk)
SCENARIO: List[Tuple[str, int, List[str]]] = [
    ("clear desk", 6, ["Laptop", "Mouse", "Keyboard"]),
    ("filling up", 6, ["Laptop", "Mouse", "Keyboard", "Pen", "Water bottle", "Lecture-notes"]),
    ("cluttered", 8, ["Laptop", "Mouse", "Keyboard", "Pen", "Pen", "Water bottle",
                      "Lecture-notes", "Markers", "Glasses"]),
    ("keys and phone arrive", 8, ["Laptop", "Mouse", "Keyboard", "Pen", "Pen", "Water bottle",
                                  "Lecture-notes", "Markers", "Glasses", "Keys", "Mobile phone"]),
    ("keys taken, phone left", 10, ["Laptop", "Mouse", "Keyboard", "Pen", "Pen", "Water bottle",
                                    "Lecture-notes", "Markers", "Glasses", "Mobile phone"]),
    ("tidied up", 8, ["Laptop", "Mouse", "Keyboard", "Mobile phone"]),
]

PALETTE = {
    "Laptop": (120, 90, 60), "Mouse": (90, 90, 110), "Keyboard": (70, 80, 95),
    "Pen": (60, 120, 150), "Water bottle": (80, 140, 120), "Lecture-notes": (200, 195, 180),
    "Markers": (140, 90, 140), "Glasses": (100, 110, 120), "Keys": (170, 150, 60),
    "Mobile phone": (60, 70, 85), "Wallet": (110, 70, 60),
}


class ScenarioDetector:
    """Stands in for Detector, playing the scenario above."""

    def __init__(self) -> None:
        self.ready = True
        self.load_error = None
        self.class_names = sorted(PALETTE.keys())
        self.last_inference_ms = 12.0
        self.confidence_threshold = 0.5
        self.review_threshold = 0.3
        self._start = time.time()
        self._layout = {}

    def load(self) -> bool:
        return True

    def stage(self) -> Tuple[str, List[str]]:
        total = sum(s[1] for s in SCENARIO)
        t = (time.time() - self._start) % total
        for name, secs, objects in SCENARIO:
            if t < secs:
                return name, objects
            t -= secs
        return SCENARIO[-1][0], SCENARIO[-1][2]

    def _box_for(self, label: str, index: int) -> Tuple[int, int, int, int]:
        """Stable position per (label, index) so boxes don't jump every frame."""
        key = (label, index)
        if key not in self._layout:
            rng = random.Random(hash(key) & 0xFFFF)
            w = rng.randint(70, 150)
            h = rng.randint(55, 110)
            x = rng.randint(30, 620 - w)
            y = rng.randint(60, 420 - h)
            self._layout[key] = (x, y, x + w, y + h)
        return self._layout[key]

    def predict(self, frame):
        _, objects = self.stage()
        confident, uncertain = [], []
        seen = {}

        for label in objects:
            seen[label] = seen.get(label, 0) + 1
            idx = seen[label]
            # Slight confidence jitter, as a real model would give.
            conf = 0.62 + 0.3 * abs(math.sin(time.time() * 0.7 + hash(label) % 10))
            confident.append(Detection(label=label, confidence=min(conf, 0.97),
                                       bbox=self._box_for(label, idx)))

        # One flickering low-confidence detection, to exercise the uncertain band.
        if int(time.time()) % 5 < 2:
            uncertain.append(Detection(label="Charging-cable", confidence=0.38,
                                       bbox=self._box_for("Charging-cable", 1)))

        return confident, uncertain

    @staticmethod
    def annotate(frame, confident, uncertain=None):
        from app.detector import Detector
        return Detector.annotate(frame, confident, uncertain)


def desk_frame(width: int = 680, height: int = 460) -> np.ndarray:
    """A plausible desk surface to draw detections on."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (58, 68, 78)
    # simple wood-ish banding so it does not look like a void
    for y in range(0, height, 14):
        shade = 4 if (y // 14) % 2 == 0 else -4
        frame[y:y + 14, :] = np.clip(frame[y:y + 14, :].astype(int) + shade, 0, 255)
    return frame


def main() -> int:
    import uvicorn
    from app import main as api
    from app.config import settings

    detector = ScenarioDetector()
    api.detector = detector
    api.pipeline.detector = detector
    settings.camera_enabled = False

    def feed() -> None:
        last_stage = None
        while True:
            stage, _ = detector.stage()
            if stage != last_stage:
                print(f"  scenario -> {stage}")
                last_stage = stage
            api.pipeline.process_frame(desk_frame())
            time.sleep(0.25)

    threading.Thread(target=feed, daemon=True, name="demo-feed").start()

    print("\n  SmartDesk demo mode")
    print("  Dashboard: http://localhost:8000")
    print("  API docs:  http://localhost:8000/docs")
    print("  Ctrl+C to stop\n")

    uvicorn.run(api.app, host="127.0.0.1", port=8000, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
