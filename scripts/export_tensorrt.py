"""
Export the fine-tuned model to a TensorRT engine.

RUN THIS ON THE JETSON, not in Colab. A TensorRT engine is compiled against
the exact GPU architecture and TensorRT version of the machine that built it,
so an engine built anywhere else will not load on the Orin.

    python scripts/export_tensorrt.py --weights models/best.pt --half

Produces models/best.engine. Then set:

    SMARTDESK_MODEL_PATH=models/best.engine
    SMARTDESK_DEVICE=0

Expect the first run to take several minutes: TensorRT is profiling kernels.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to TensorRT")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--half",
        action="store_true",
        help="FP16 precision. Recommended on Orin: roughly 2x faster, negligible accuracy loss.",
    )
    parser.add_argument("--workspace", type=int, default=4, help="Build workspace in GiB")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(
            f"No weights at {weights}. Copy best.pt over from your training run first."
        )

    from ultralytics import YOLO

    print(f"Exporting {weights} to TensorRT (imgsz={args.imgsz}, half={args.half})")
    print("This takes a few minutes on first build.\n")

    model = YOLO(str(weights))
    path = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=args.half,
        workspace=args.workspace,
        device=0,
    )

    print(f"\nEngine written to: {path}")
    print("Set SMARTDESK_MODEL_PATH to that path and SMARTDESK_DEVICE=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
