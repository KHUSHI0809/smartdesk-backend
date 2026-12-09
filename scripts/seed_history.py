"""
Generate synthetic desk history for development.

    python3 scripts/seed_history.py --days 21 --db data/dev.db

WHAT THIS IS FOR. The routine model cannot be built or tested until weeks of
observations exist. This script fabricates a plausible history so the model,
the queries and the dashboard can be developed and tested before, or instead
of, waiting for real data to accumulate.

WHAT THIS IS NOT FOR. Do not seed the database you demonstrate from. The
whole claim of the routine feature is that it learned your actual habits, and
a grader is entitled to ask. Keep synthetic data in a separate file
(data/dev.db) and leave data/smartdesk.db for real observations.

The generated day has a shape: a laptop and mouse arrive in the morning and
stay, keys and a phone come and go, a water bottle appears in the afternoon,
and everything leaves in the evening. Weekends are quieter. Random gaps
simulate the Jetson being switched off, so the coverage logic gets exercised
rather than being handed a perfect record.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import Database  # noqa: E402

# item -> (arrive hour, leave hour, probability of showing up at all,
#          how fragmented its presence is)
WEEKDAY_HABITS: Dict[str, Tuple[int, int, float, float]] = {
    "Laptop":       (9, 18, 0.95, 0.05),
    "Mouse":        (9, 18, 0.90, 0.05),
    "Keyboard":     (9, 18, 0.85, 0.05),
    "Mobile phone": (9, 21, 0.90, 0.45),
    "Keys":         (9, 18, 0.80, 0.35),
    "Wallet":       (9, 18, 0.60, 0.40),
    "Water bottle": (13, 19, 0.70, 0.25),
    "Lecture-notes": (10, 16, 0.50, 0.30),
    "Glasses":      (9, 20, 0.65, 0.20),
    "Pen":          (10, 17, 0.55, 0.35),
}

WEEKEND_SCALE = 0.35   # much less likely to be at the desk
FRAME_INTERVAL = 0.2   # must match SMARTDESK_INFERENCE_INTERVAL


def resolve_zone(name: str):
    if not name or name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        print(f"Unknown timezone {name!r}, using UTC", file=sys.stderr)
        return timezone.utc


def day_bounds(day: datetime) -> Tuple[float, float]:
    """Midnight to midnight in the day's own timezone, not in UTC."""
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def observed_windows(day: datetime, rng: random.Random) -> List[Tuple[float, float]]:
    """
    When the system was running that day. Deliberately imperfect: a late
    start, an afternoon gap now and then, an occasional day entirely missed.
    """
    start_of_day, _ = day_bounds(day)
    if rng.random() < 0.10:
        return []  # device off all day

    on = start_of_day + rng.uniform(7.5, 9.5) * 3600
    off = start_of_day + rng.uniform(18.0, 22.0) * 3600

    if rng.random() < 0.25:  # a gap somewhere in the middle
        gap_start = on + rng.uniform(0.3, 0.7) * (off - on)
        gap_end = gap_start + rng.uniform(0.5, 3.0) * 3600
        if gap_end < off:
            return [(on, gap_start), (gap_end, off)]
    return [(on, off)]


def presence_for(
    item: str, day: datetime, rng: random.Random, weekend: bool
) -> List[Tuple[float, float]]:
    arrive_h, leave_h, probability, fragmentation = WEEKDAY_HABITS[item]
    if weekend:
        probability *= WEEKEND_SCALE
    if rng.random() > probability:
        return []

    start_of_day, _ = day_bounds(day)
    arrive = start_of_day + (arrive_h + rng.gauss(0, 0.6)) * 3600
    leave = start_of_day + (leave_h + rng.gauss(0, 0.9)) * 3600
    if leave <= arrive:
        return []

    # Break the stretch up according to how fidgety the item is.
    spans: List[Tuple[float, float]] = []
    cursor = arrive
    while cursor < leave:
        chunk = rng.uniform(0.5, 3.0) * 3600
        end = min(cursor + chunk, leave)
        spans.append((cursor, end))
        if rng.random() < fragmentation:
            cursor = end + rng.uniform(0.2, 1.5) * 3600  # taken away a while
        else:
            cursor = end
    return spans


def clip(spans, windows):
    """Keep only the parts of a presence span the system was awake for."""
    out = []
    for s_start, s_end in spans:
        for w_start, w_end in windows:
            a, b = max(s_start, w_start), min(s_end, w_end)
            if b - a > 120:
                out.append((a, b))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed synthetic desk history")
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--db", default="data/dev.db")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument(
        "--timezone", default=os.environ.get("SMARTDESK_TIMEZONE", "UTC"),
        help="Generate the day's shape in this zone. Must match "
             "SMARTDESK_TIMEZONE or the learned peaks land at the wrong hour.",
    )
    parser.add_argument(
        "--frame-step", type=float, default=60.0,
        help="Seconds between synthetic frame rows. Lower is more realistic "
             "and much slower; the default keeps the file small while leaving "
             "coverage per hour correct.",
    )
    args = parser.parse_args()

    if "smartdesk.db" in args.db:
        print("Refusing to seed smartdesk.db. Use a separate file such as "
              "data/dev.db and keep real observations separate.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    db = Database(args.db)

    zone = resolve_zone(args.timezone)
    today = datetime.now(zone).replace(hour=0, minute=0, second=0, microsecond=0)
    frames = 0
    intervals = 0

    # Each synthetic frame row stands for `frame-step` seconds of running, so
    # the per-hour counts still imply the right coverage.
    rows_per_second = 1.0 / FRAME_INTERVAL
    frames_per_row = args.frame_step * rows_per_second

    # Includes today (offset 0), clipped to the current moment, because the
    # digest and the "today over the baseline" overlay both describe today
    # and would otherwise have nothing to show.
    now_epoch = datetime.now(zone).timestamp()

    for offset in range(args.days - 1, -1, -1):
        day = today - timedelta(days=offset)
        weekend = day.weekday() >= 5
        windows = observed_windows(day, rng)
        if offset == 0:
            windows = [(s, min(e, now_epoch)) for s, e in windows if s < now_epoch]
        if not windows:
            continue

        # Which items are where, so frame object counts are consistent with
        # the intervals rather than invented separately.
        spans_by_item = {
            item: clip(presence_for(item, day, rng, weekend), windows)
            for item in WEEKDAY_HABITS
        }

        for item, spans in spans_by_item.items():
            for start, end in spans:
                interval_id = db.open_interval(item, start, rng.uniform(0.55, 0.92))
                # An interval still running right now stays open, as the live
                # tracker would leave it.
                if offset == 0 and end >= now_epoch - 120:
                    intervals += 1
                    continue
                db.close_interval(interval_id, end)
                intervals += 1

        for w_start, w_end in windows:
            t = w_start
            while t < w_end:
                present = [
                    item for item, spans in spans_by_item.items()
                    if any(s <= t < e for s, e in spans)
                ]
                count = len(present)
                level = ("OVERLOADED" if count >= 11
                         else "CLUTTERED" if count >= 8 else "CLEAR")
                db.record_frame(
                    object_count=count,
                    uncertain_count=rng.randint(0, 2),
                    clutter_level=level,
                    detections=[
                        {"label": i, "confidence": round(rng.uniform(0.55, 0.95), 3),
                         "bbox": [0, 0, 10, 10]}
                        for i in present
                    ],
                    inference_ms=rng.uniform(18, 45),
                    epoch=t,
                )
                frames += 1
                t += args.frame_step

    # Make the frame counts imply the coverage they stand for.
    print(f"\nSeeded {args.db}")
    print(f"  timezone {args.timezone}")
    print(f"  {args.days} days requested")
    print(f"  {intervals} presence intervals")
    print(f"  {frames} frame rows (each standing for {args.frame_step:.0f}s of running)")
    print(f"\nNOTE: each row represents {frames_per_row:.0f} real frames. Set")
    print(f"  SMARTDESK_INFERENCE_INTERVAL={args.frame_step}")
    print("when running against this database so coverage is computed correctly.")
    print("\nThis is synthetic data for development. Do not demonstrate from it.")
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
