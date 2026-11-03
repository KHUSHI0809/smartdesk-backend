"""
Fine-tune YOLOv8-nano on the Study Desk Items dataset.

Run this in Google Colab on a T4, not on the Jetson. The Jetson Orin is an
inference device; training 1,208 images on it is slow and it will throttle.

    python train/train.py --data datasets/study-desk-items-1/data.yaml --epochs 100

Augmentation is turned up because the dataset is small (1,208 images), which
is the generalisation risk named in the proposal.

The result you care about is runs/detect/smartdesk/weights/best.pt. Copy that
to the Jetson at models/best.pt, then run scripts/export_tensorrt.py there.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8-nano for SmartDesk")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Starting checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="'0' for GPU, 'cpu' otherwise")
    parser.add_argument("--name", default="smartdesk")
    parser.add_argument("--patience", type=int, default=25, help="Early-stopping patience")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"data.yaml not found at {data_path}. Run download_dataset.py first.")

    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        patience=args.patience,
        # --- augmentation, tuned for a small dataset ---
        hsv_h=0.015,    # slight hue jitter
        hsv_s=0.7,      # saturation
        hsv_v=0.4,      # brightness, covers lighting variation across desks
        degrees=15.0,   # rotation, desks get photographed at different angles
        translate=0.1,
        scale=0.5,
        fliplr=0.5,     # horizontal flip
        flipud=0.0,     # no vertical flip: desks are never upside down
        mosaic=1.0,
        erasing=0.4,    # random erasing, approximates partial occlusion
        plots=True,
    )

    metrics = model.val()
    print("\n=== Validation ===")
    print(f"mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"Precision    : {metrics.box.mp:.4f}")
    print(f"Recall       : {metrics.box.mr:.4f}")

    # Per-class numbers matter here: the proposal commits to reporting
    # precision and recall on the essential classes specifically.
    print("\n=== Per class (AP@0.5) ===")
    names = model.names
    try:
        for idx, ap in enumerate(metrics.box.ap50):
            print(f"{names[idx]:<20} {ap:.4f}")
    except Exception:
        print("(per-class breakdown unavailable)")

    weights = Path("runs/detect") / args.name / "weights" / "best.pt"
    print(f"\nBest weights: {weights}")
    print("Copy to the Jetson as models/best.pt, then run scripts/export_tensorrt.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
