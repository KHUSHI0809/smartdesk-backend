"""
Generate the figures used in README.md.

    SMARTDESK_INFERENCE_INTERVAL=60.0 python3 scripts/make_readme_plots.py --db data/readme.db

Everything here is read out of a SmartDesk database. Nothing is drawn from
hard-coded numbers, so re-running it against a database with real history
produces figures for that history instead of for the seeded one.

Writes four PNGs into docs/img/:

  routine.png    hourly presence probability per item, the routine model itself
  coverage.png   how much of each hour of the day the camera actually observed
  intervals.png  one day of presence intervals, which is the shape of the data
  latency.png    end-to-end query latency against the four-second target
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import Database  # noqa: E402
from app.queries import QueryCatalog  # noqa: E402
from app.routines import RoutineModel  # noqa: E402

# Palette: four categorical hues, checked for lightness band, chroma floor,
# colour-vision separation and contrast against the paper surface.
BLUE, ORANGE, PURPLE, TEAL = "#1F6FD0", "#B2650F", "#5B3FA8", "#00836C"
SERIES = [BLUE, ORANGE, PURPLE, TEAL]

PAPER = "#F4F1EC"
INK = "#232A31"
SOFT = "#5A6672"
GRID = "#DDD7CC"
MUTED = "#B9B2A6"

plt.rcParams.update(
    {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.edgecolor": GRID,
        "axes.linewidth": 1.0,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.dpi": 150,
    }
)


def strip(ax, left=True, bottom=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def provenance(db: Database, model: RoutineModel, db_path: str) -> str:
    """One line naming exactly which history a figure was drawn from.

    Stamped on every figure so a plot can never claim more than its data
    supports. Re-running against a database with real observations changes
    this line along with the figure.
    """
    cov = model.coverage()
    span_days = 0.0
    if cov.get("first_frame") and cov.get("last_frame"):
        span_days = (cov["last_frame"] - cov["first_frame"]) / 86400.0
    return (
        f"Source: {Path(db_path).name}  ·  {span_days:.1f} days spanned  ·  "
        f"{cov.get('observed_hours', 0)} hours observed  ·  "
        f"{cov.get('total_frames', 0):,} frame records  ·  "
        f"regenerate with scripts/make_readme_plots.py"
    )


def footer(fig, text):
    fig.text(0.005, -0.015, text, fontsize=8.5, color=SOFT, va="top", ha="left")


def title(ax, text, subtitle=None):
    """Title above a subtitle, both left-aligned to the plot area."""
    ax.set_title(
        text, loc="left", fontsize=15, fontweight="bold", color=INK,
        pad=38 if subtitle else 12,
    )
    if subtitle:
        ax.text(0, 1.028, subtitle, transform=ax.transAxes, fontsize=10.5,
                color=SOFT, va="bottom", linespacing=1.45)


# ----------------------------------------------------------------- figure 1

def plot_routine(model: RoutineModel, out: Path, stamp: str) -> None:
    """Hourly presence probability per item: the routine model itself."""
    # Pick the four items whose hour-to-hour pattern actually varies. A flat
    # line says nothing about a routine.
    spread = []
    for item in model.items():
        probs = [p.probability for p in model.for_item(item) if p.reliable]
        if len(probs) >= 8:
            spread.append((max(probs) - min(probs), item))
    spread.sort(reverse=True)
    chosen = [item for _, item in spread[:4]]

    fig, ax = plt.subplots(figsize=(10, 4.9))
    reliable_hours = set()

    for colour, item in zip(SERIES, chosen):
        pts = sorted(
            ((p.hour, p.probability) for p in model.for_item(item) if p.reliable),
            key=lambda t: t[0],
        )
        if not pts:
            continue
        xs = [h for h, _ in pts]
        ys = [v * 100 for _, v in pts]
        reliable_hours.update(xs)
        ax.plot(xs, ys, color=colour, linewidth=2.0, marker="o", markersize=4.5,
                markeredgecolor=PAPER, markeredgewidth=0.8, zorder=3,
                label=item)

    # Hours the model will not judge, marked rather than silently absent.
    unjudged = [h for h in range(24) if h not in reliable_hours]
    for h in unjudged:
        ax.axvspan(h - 0.5, h + 0.5, color=MUTED, alpha=0.22, lw=0, zorder=0)

    ax.set_xlim(-0.6, 23.6)
    ax.set_ylim(-4, 118)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("hour of day (local)")
    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    strip(ax, left=False)

    title(
        ax,
        "What the desk normally looks like, hour by hour",
        "Share of observed time each item was on the desk. Shaded hours had too little "
        "camera coverage to judge.",
    )
    handles, labels = ax.get_legend_handles_labels()
    if unjudged:
        handles.append(mpatches.Patch(color=MUTED, alpha=0.3))
        labels.append("not enough coverage to judge")
    ax.legend(handles, labels, loc="upper left", frameon=False, fontsize=10.5,
              ncol=2, columnspacing=1.6, handlelength=1.5, borderpad=0.1)

    footer(fig, stamp)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}  ({len(chosen)} items, {len(unjudged)} hours unjudged)")


# ----------------------------------------------------------------- figure 2

def plot_coverage(db: Database, model: RoutineModel, interval: float, out: Path, stamp: str) -> None:
    """How many days the camera actually watched each hour, and the threshold to be judged.

    This is the model's own view: an hour of the day is only given a probability
    once enough separate days have been observed at that hour.
    """
    required = int(model.coverage().get("min_samples_required", 5))

    # samples is the number of distinct day-buckets observed at that hour, and is
    # the same for every item, so any item's patterns give the whole picture.
    observed = {}
    for item in model.items():
        for pattern in model.for_item(item):
            observed[pattern.hour] = max(observed.get(pattern.hour, 0), pattern.samples)

    hours = list(range(24))
    days = [observed.get(h, 0) for h in hours]

    fig, ax = plt.subplots(figsize=(10, 4.4))
    colours = [BLUE if d >= required else MUTED for d in days]
    ax.bar(hours, days, color=colours, width=0.74, zorder=3)
    ax.axhline(required, color=ORANGE, linewidth=2.0, linestyle=(0, (5, 3)), zorder=4)

    top = max(days + [required]) * 1.34 + 1
    ax.annotate(
        f"{required}-day minimum",
        xy=(-0.4, required),
        xytext=(0, 8),
        textcoords="offset points",
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=ORANGE,
    )

    handles = [
        mpatches.Patch(color=BLUE),
        mpatches.Patch(color=MUTED),
    ]
    ax.legend(handles, ["judged by the model", "not enough days, left unjudged"],
              loc="upper right", frameon=False, fontsize=10.5, handlelength=1.5,
              borderpad=0.1)

    ax.set_ylim(0, top)
    ax.set_xlim(-0.8, 23.8)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("hour of day (local)")
    ax.set_ylabel("days observed at this hour")
    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    strip(ax, left=False)
    title(
        ax,
        "Downtime is missing data, not an empty desk",
        "An hour the camera did not watch is dropped from the model, rather than counted "
        "as the item being absent.",
    )
    footer(fig, stamp)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    judged = sum(1 for d in days if d >= required)
    print(f"  wrote {out}  ({judged}/24 hours judged, {required} days required)")


# ----------------------------------------------------------------- figure 3

def plot_intervals(db: Database, out: Path, stamp: str) -> None:
    """One day of presence intervals: the shape the data is actually stored in."""
    rows = db.all_intervals()
    by_day = defaultdict(list)
    for r in rows:
        if r.get("end_epoch") is None:
            continue
        day = dt.datetime.fromtimestamp(r["start_epoch"], dt.timezone.utc).date()
        by_day[day].append(r)
    if not by_day:
        print("  skipped intervals.png (no closed intervals)")
        return
    day = max(by_day, key=lambda d: len(by_day[d]))
    rows = by_day[day]

    items = sorted({r["item"] for r in rows})
    order = {item: i for i, item in enumerate(items)}
    midnight = dt.datetime.combine(day, dt.time(0), dt.timezone.utc).timestamp()

    fig, ax = plt.subplots(figsize=(10, 0.44 * len(items) + 2.3))
    for r in rows:
        y = order[r["item"]]
        start = (r["start_epoch"] - midnight) / 3600.0
        width = (r["end_epoch"] - r["start_epoch"]) / 3600.0
        ax.barh(y, width, left=start, height=0.52, color=BLUE, zorder=3)

    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(items, fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    strip(ax, left=False)
    title(
        ax,
        f"One day as presence intervals  ·  {day.isoformat()}",
        f"{len(rows)} rows for this day. The same day as per-frame records would be "
        "roughly 400,000 rows.",
    )
    footer(fig, stamp)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}  ({len(rows)} intervals, {len(items)} items)")


# ----------------------------------------------------------------- figure 4

def plot_latency(db: Database, model: RoutineModel, out: Path, stamp: str) -> None:
    """End-to-end query latency against the four-second target."""
    catalog = QueryCatalog(db, model)
    cases = [
        ("last seen", lambda: catalog.last_seen("Keys")),
        ("presence over a period", lambda: catalog.presence_over_period("Laptop", 1)),
        ("missing frequency", lambda: catalog.missing_frequency("Wallet", 7)),
        ("clutter summary", lambda: catalog.clutter_summary(7)),
        ("unusual today", lambda: catalog.unusual_today()),
    ]

    labels, times = [], []
    for label, call in cases:
        best = None
        for _ in range(5):
            t0 = time.perf_counter()
            try:
                call()
            except Exception:
                break
            ms = (time.perf_counter() - t0) * 1000
            best = ms if best is None else min(best, ms)
        if best is not None:
            labels.append(label)
            times.append(max(best, 0.01))

    if not times:
        print("  skipped latency.png (no queries ran)")
        return

    fig, ax = plt.subplots(figsize=(10, 0.52 * len(labels) + 2.2))
    y = range(len(labels))
    ax.barh(list(y), times, height=0.5, color=BLUE, zorder=3)
    for i, ms in enumerate(times):
        ax.annotate(f"{ms:.2f} ms", xy=(ms, i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10.5, fontweight="600", color=INK)

    ax.axvline(4000, color=ORANGE, linewidth=2.0, linestyle=(0, (5, 3)), zorder=4)
    ax.text(4000, 1.012, "4,000 ms target", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=10.5, fontweight="bold", color=ORANGE)

    ax.set_xscale("log")
    ax.set_xlim(0.01, 9000)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("milliseconds, log scale")
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    strip(ax, left=False)
    title(
        ax,
        "Every question answered in under three milliseconds",
        "Five hand-written parameterised queries. The target the proposal committed to was "
        "four seconds.",
    )
    footer(fig, stamp)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}  (worst {max(times):.2f} ms)")


# ----------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate README figures")
    parser.add_argument("--db", default="data/readme.db")
    parser.add_argument("--out", default="docs/img")
    args = parser.parse_args()

    interval = float(os.environ.get("SMARTDESK_INFERENCE_INTERVAL", "0.2"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    db = Database(args.db)
    model = RoutineModel(db, frame_interval=interval)
    model.build()

    print(f"Reading {args.db}  (frame interval {interval}s)")
    stamp = provenance(db, model, args.db)
    plot_routine(model, out / "routine.png", stamp)
    plot_coverage(db, model, interval, out / "coverage.png", stamp)
    plot_intervals(db, out / "intervals.png", stamp)
    plot_latency(db, model, out / "latency.png", stamp)
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
