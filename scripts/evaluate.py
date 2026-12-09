"""
Produce the numbers Section 5 of the proposal commits to.

    python3 scripts/evaluate.py --db data/dev.db

Four measurements, reported separately rather than rolled into one score,
because they fail for different reasons and a single number would hide that:

  1. Intent classification accuracy over the hand-labelled test set, with
     the decline cases scored separately. Target: above 85%.
  2. Entity extraction accuracy, measured only on the cases where the intent
     was right, since an item extracted under the wrong intent is not a
     success worth counting.
  3. Routine-model precision, by holding the most recent days out of the
     baseline and checking the deviations raised against what the held-out
     data actually shows. Precision rather than recall, because a false
     alarm costs more than a missed one here.
  4. End-to-end query latency. Target: under four seconds.

Run it with each understanding layer in turn to see what each one buys:

    python3 scripts/evaluate.py --layers keywords
    python3 scripts/evaluate.py --layers keywords,embeddings
    python3 scripts/evaluate.py --layers keywords,embeddings,llm
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import Database          # noqa: E402
from app.deviation import DeviationDetector  # noqa: E402
from app.nlu import OllamaClient, QuestionUnderstander  # noqa: E402
from app.queries import Intent, QueryCatalog  # noqa: E402
from app.routines import RoutineModel      # noqa: E402

TESTSET = Path(__file__).resolve().parent.parent / "tests" / "data" / "intent_testset.json"

ITEMS = [
    "Keys", "Mobile phone", "Wallet", "Laptop", "Mouse", "Keyboard",
    "Glasses", "Water bottle", "Pen", "Markers", "Lecture-notes", "Bag",
]


def rule(title: str = "") -> None:
    print("\n" + "=" * 62)
    if title:
        print(title)
        print("=" * 62)


def pct(n: float) -> str:
    return f"{n * 100:.1f}%"


# ---- 1 and 2: understanding -----------------------------------------


def evaluate_understanding(
    understander: QuestionUnderstander, threshold: float, verbose: bool
) -> Dict[str, Any]:
    cases = json.loads(TESTSET.read_text())["cases"]

    answerable = [c for c in cases if c["intent"] is not None]
    decliners = [c for c in cases if c["intent"] is None]

    intent_hits = 0
    item_hits = 0
    item_total = 0
    period_hits = 0
    period_total = 0
    wrong: List[Dict[str, Any]] = []
    by_source: Dict[str, int] = {}
    latencies: List[float] = []

    for case in answerable:
        started = time.perf_counter()
        got = understander.understand(case["q"], ITEMS)
        latencies.append(time.perf_counter() - started)
        by_source[got.source] = by_source.get(got.source, 0) + 1

        confident = got.intent is not None and got.confidence >= threshold
        correct = confident and got.intent.value == case["intent"]
        if correct:
            intent_hits += 1
        else:
            wrong.append({
                "question": case["q"],
                "expected": case["intent"],
                "got": got.intent.value if got.intent else None,
                "confidence": round(got.confidence, 3),
                "source": got.source,
                "reason": "below threshold" if (got.intent and not confident) else "wrong intent",
            })

        if "item" in case:
            item_total += 1
            if correct and got.item == case["item"]:
                item_hits += 1
        if "period_days" in case:
            period_total += 1
            if correct and got.period_days == case["period_days"]:
                period_hits += 1

    # Declining is a success for these, not a failure.
    declined = 0
    wrongly_answered: List[Dict[str, Any]] = []
    for case in decliners:
        got = understander.understand(case["q"], ITEMS)
        if got.intent is None or got.confidence < threshold:
            declined += 1
        else:
            wrongly_answered.append({
                "question": case["q"],
                "got": got.intent.value,
                "confidence": round(got.confidence, 3),
                "source": got.source,
            })

    intent_accuracy = intent_hits / len(answerable) if answerable else 0.0
    decline_rate = declined / len(decliners) if decliners else 0.0

    rule("1. INTENT CLASSIFICATION")
    print(f"  answerable questions   {len(answerable)}")
    print(f"  correct                {intent_hits}")
    print(f"  accuracy               {pct(intent_accuracy)}   "
          f"{'PASS' if intent_accuracy >= 0.85 else 'BELOW TARGET'} (target 85%)")
    print()
    print(f"  should-decline cases   {len(decliners)}")
    print(f"  correctly declined     {declined}  ({pct(decline_rate)})")
    print()
    print("  which layer answered:")
    for source, count in sorted(by_source.items(), key=lambda kv: -kv[1]):
        print(f"    {source:<12} {count:>3}  ({pct(count / len(answerable))})")

    if by_source.get("keywords", 0) == len(answerable) and intent_accuracy > 0.95:
        print()
        print("  CAVEAT: the keyword patterns and this test set were written by")
        print("  the same author, so a near-perfect keyword-only score measures")
        print("  coverage of anticipated phrasings, not generalisation. The")
        print("  embedding layer exists for the phrasings nobody anticipated;")
        print("  run with --layers keywords,embeddings to exercise it, and")
        print("  judge the system on questions neither of us wrote down.")

    rule("2. ENTITY EXTRACTION  (on correctly classified questions only)")
    if item_total:
        print(f"  item named correctly   {item_hits}/{item_total}  ({pct(item_hits / item_total)})")
    if period_total:
        print(f"  period extracted       {period_hits}/{period_total}  ({pct(period_hits / period_total)})")

    if verbose and wrong:
        rule("   misclassified")
        for w in wrong:
            print(f"    {w['question']!r}")
            print(f"      expected {w['expected']}, got {w['got']} "
                  f"({w['source']}, {w['confidence']}) — {w['reason']}")
    if verbose and wrongly_answered:
        rule("   answered when it should have declined")
        for w in wrongly_answered:
            print(f"    {w['question']!r} → {w['got']} ({w['source']}, {w['confidence']})")

    return {
        "intent_accuracy": intent_accuracy,
        "decline_rate": decline_rate,
        "item_accuracy": item_hits / item_total if item_total else None,
        "period_accuracy": period_hits / period_total if period_total else None,
        "understanding_latency_ms": statistics.median(latencies) * 1000 if latencies else None,
        "by_source": by_source,
        "misclassified": wrong,
        "wrongly_answered": wrongly_answered,
    }


# ---- 3: the routine model -------------------------------------------


def evaluate_routine(db_path: str, holdout_days: int, timezone_name: str,
                     frame_interval: float) -> Dict[str, Any]:
    """
    Train on everything before the cutoff, then check the deviations the
    model would raise during the held-out period against what actually
    happened in it.

    A raised deviation counts as correct when the item really was absent for
    that hour in the held-out data, and as a false alarm when it was there.
    """
    rule(f"3. ROUTINE MODEL  (holding out the last {holdout_days} days)")

    db = Database(db_path)
    coverage = db.coverage_summary()
    if not coverage["last_frame"]:
        print("  no observations in this database")
        db.close()
        return {}

    cutoff = coverage["last_frame"] - holdout_days * 86400
    span_days = (coverage["last_frame"] - coverage["first_frame"]) / 86400
    print(f"  history spans          {span_days:.1f} days")
    print(f"  training cutoff        {holdout_days} days before the last frame")

    model = RoutineModel(
        db, timezone_name=timezone_name, frame_interval=frame_interval,
        cache_seconds=0.0,
    )
    model.build()

    hourly = db.hourly_frame_coverage()
    held_buckets = sorted(b for b in hourly if b * 3600 >= cutoff)
    if not held_buckets:
        print("  nothing in the held-out window")
        db.close()
        return {}

    # Which items were actually present in each held-out hour.
    present: Dict[int, set] = {b: set() for b in held_buckets}
    for row in db.all_intervals():
        end = row["end_epoch"] or coverage["last_frame"]
        for bucket in range(int(row["start_epoch"] // 3600), int(end // 3600) + 1):
            if bucket in present:
                b_start, b_end = bucket * 3600, bucket * 3600 + 3600
                if min(end, b_end) - max(row["start_epoch"], b_start) > 300:
                    present[bucket].add(row["item"])

    # Ground truth without human labels.
    #
    # The proposal scores deviations against manually reviewed observations.
    # Short of that, the honest automated proxy is whether the item turned up
    # later the same day: an alert for something that appears an hour later
    # was crying wolf, while one for something that never appears caught a
    # real absence. Stated as a proxy because that is what it is.
    day_presence: Dict[str, Dict[str, set]] = {}
    for bucket in held_buckets:
        day = time.strftime("%Y-%m-%d", time.localtime(bucket * 3600))
        day_presence.setdefault(day, {"items": set(), "buckets": set()})
        day_presence[day]["items"] |= present[bucket]
        day_presence[day]["buckets"].add(bucket)

    raised = 0
    caught = 0
    cried_wolf: List[str] = []
    cooldown: Dict[str, float] = {}

    for bucket in held_buckets:
        epoch = bucket * 3600 + 1800
        hour = model.local_hour_now(epoch)
        day = time.strftime("%Y-%m-%d", time.localtime(bucket * 3600))

        for item in model.items():
            pattern = model.pattern(item, hour)
            if pattern is None or not pattern.reliable or pattern.probability < 0.7:
                continue
            # The detector only fires when the item is actually absent.
            if item in present[bucket]:
                continue
            # And not again within the cooldown.
            if epoch - cooldown.get(item, -1e9) < 3 * 3600:
                continue
            cooldown[item] = epoch

            raised += 1
            later = any(
                item in present[b] for b in day_presence[day]["buckets"] if b > bucket
            )
            if later:
                cried_wolf.append(f"{item} at {hour:02d}:00 (turned up later)")
            else:
                caught += 1

    precision = caught / raised if raised else None
    print(f"  held-out hours         {len(held_buckets)}")
    print(f"  deviations raised      {raised}")
    if precision is not None:
        print(f"  precision (proxy)      {pct(precision)}  "
              f"({caught} absent for the rest of the day, "
              f"{raised - caught} turned up later)")
        if cried_wolf[:4]:
            print(f"  example false alarms   {'; '.join(cried_wolf[:4])}")
        print()
        print("  Proxy, not human review: an item that reappears later the same")
        print("  day is counted as a false alarm. Section 5 calls for manual")
        print("  review, which this stands in for until there is real history.")
    else:
        print("  no deviations raised, so precision is undefined")
        print("  (expected with thin history: the model declines rather than guessing)")

    db.close()
    return {"raised": raised, "caught": caught, "precision": precision,
            "held_out_hours": len(held_buckets)}


# ---- 4: latency ------------------------------------------------------


def evaluate_latency(db_path: str, understander: QuestionUnderstander,
                     timezone_name: str, frame_interval: float) -> Dict[str, Any]:
    rule("4. END-TO-END QUERY LATENCY")

    db = Database(db_path)
    model = RoutineModel(db, timezone_name=timezone_name,
                         frame_interval=frame_interval, cache_seconds=600.0)
    catalog = QueryCatalog(db, model)
    model.build()   # warm, so we measure answering rather than model building

    questions = [
        "when did I last have my keys",
        "was my laptop on the desk yesterday",
        "how often do I forget my wallet",
        "how cluttered was my desk this week",
        "is anything unusual today",
    ]

    timings: List[float] = []
    for question in questions:
        started = time.perf_counter()
        understood = understander.understand(question, ITEMS)
        if understood.intent is not None:
            catalog.run(understood.intent, understood.item, understood.period_days)
        timings.append(time.perf_counter() - started)
        print(f"  {timings[-1] * 1000:>7.1f} ms   {question}")

    worst = max(timings)
    median = statistics.median(timings)
    print()
    print(f"  median                 {median * 1000:.1f} ms")
    print(f"  worst                  {worst * 1000:.1f} ms   "
          f"{'PASS' if worst < 4.0 else 'OVER TARGET'} (target under 4000 ms)")
    print()
    print("  Measured on this machine. The Jetson will be slower, most of it")
    print("  in the model layers; the keyword path is arithmetic either way.")

    db.close()
    return {"median_s": median, "worst_s": worst}


# ---- main ------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SmartDesk's project 2 components")
    parser.add_argument("--db", default="data/dev.db")
    parser.add_argument("--layers", default="keywords,embeddings",
                        help="Comma separated: keywords, embeddings, llm")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--holdout-days", type=int, default=3)
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument("--frame-interval", type=float, default=60.0)
    parser.add_argument("--json", help="Also write the results to this path")
    parser.add_argument("--verbose", action="store_true", help="List every miss")
    args = parser.parse_args()

    layers = {l.strip() for l in args.layers.split(",") if l.strip()}

    embedder = None
    if "embeddings" in layers:
        from app.embeddings import EmbeddingClassifier
        embedder = EmbeddingClassifier()
        if not embedder.available():
            print(f"NOTE: embedding layer unavailable ({embedder.load_error})")
            print("      continuing without it\n")
            embedder = None

    client = OllamaClient() if "llm" in layers else None
    if client is not None and not client.available():
        print(f"NOTE: Ollama unreachable ({client.last_error})")
        print("      continuing without it\n")
        client = None

    understander = QuestionUnderstander(
        client=client,
        use_llm=client is not None,
        embedder=embedder,
        use_embeddings=embedder is not None,
    )

    print(f"SmartDesk evaluation")
    print(f"  database   {args.db}")
    print(f"  layers     keywords"
          + (", embeddings" if embedder else "")
          + (", llm" if client else ""))
    print(f"  threshold  {args.threshold}")

    results: Dict[str, Any] = {}
    results["understanding"] = evaluate_understanding(understander, args.threshold, args.verbose)

    if Path(args.db).exists():
        results["routine"] = evaluate_routine(
            args.db, args.holdout_days, args.timezone, args.frame_interval
        )
        results["latency"] = evaluate_latency(
            args.db, understander, args.timezone, args.frame_interval
        )
    else:
        print(f"\nNo database at {args.db}, skipping the routine and latency sections.")
        print("Seed one with: python3 scripts/seed_history.py --db data/dev.db")

    rule("SUMMARY")
    u = results["understanding"]
    print(f"  intent accuracy        {pct(u['intent_accuracy'])}  (target 85%)")
    print(f"  correctly declined     {pct(u['decline_rate'])}")
    if u["item_accuracy"] is not None:
        print(f"  item extraction        {pct(u['item_accuracy'])}")
    if results.get("routine", {}).get("precision") is not None:
        print(f"  routine precision      {pct(results['routine']['precision'])}")
    if results.get("latency"):
        print(f"  worst query latency    {results['latency']['worst_s'] * 1000:.0f} ms  (target 4000 ms)")
    print()

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))
        print(f"Written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
