"""
Download the Study Desk Items dataset from Roboflow Universe.

    python train/download_dataset.py --api-key YOUR_ROBOFLOW_KEY

Get a free key at https://app.roboflow.com (Settings -> API keys). The
dataset lands in datasets/study-desk-items-N/ with a data.yaml that
train/train.py reads.

Dataset: https://universe.roboflow.com/ml-project-cgiwz/study-desk-items-mj9y1
License: CC BY 4.0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORKSPACE = "ml-project-cgiwz"
PROJECT = "study-desk-items-mj9y1"
VERSION = 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Study Desk Items dataset")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (or set ROBOFLOW_API_KEY)",
    )
    parser.add_argument("--version", type=int, default=VERSION)
    parser.add_argument("--output", default="datasets")
    args = parser.parse_args()

    if not args.api_key:
        print(
            "No API key. Pass --api-key or set ROBOFLOW_API_KEY.\n"
            "Free key: https://app.roboflow.com -> Settings -> API keys",
            file=sys.stderr,
        )
        return 1

    try:
        from roboflow import Roboflow
    except ImportError:
        print("pip install roboflow", file=sys.stderr)
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)

    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(args.version).download("yolov8")

    print(f"\nDataset ready at: {dataset.location}")
    print(f"Point training at: {Path(dataset.location) / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
