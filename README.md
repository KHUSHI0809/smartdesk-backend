# SmartDesk

**Workspace Awareness and Memory on NVIDIA Jetson Orin**

Khushi Shah · UMBC · Computer Vision + AI

SmartDesk watches a desk through a camera on a Jetson Orin and turns what it sees into decisions rather than bounding boxes.

**Project 1** answered what is on the desk right now: it detects 22 desk-object classes, scores clutter against a threshold, and alerts when an item the user marked essential disappears.

**Project 2** answers what the desk has been doing. It records how long each item spends on the desk, learns from that history when each one is normally there, raises an alert when a habit breaks, and lets the whole record be queried in plain English.

```
"When did I last have my keys?"
→ Your keys were last on the desk 1d 5h ago, after sitting there for 19 minutes.
```

| Monitor · what is on the desk now | Memory · what the desk has been doing |
| --- | --- |
| ![The Monitor view: live annotated camera feed, a green CLEAR verdict panel, essential item states, and a decision log with the evidence behind each entry.](docs/img/dashboard-monitor.png) | ![The Memory view: a question answered in plain English with the understanding layer and confidence shown beneath it, a per-item summary for today, and a chart of normal hours with today marked over it.](docs/img/dashboard-memory.png) |

---

## Contents

- [What it does](#what-it-does)
- [Figures](#figures)
- [Architecture](#architecture)
- [Decision logic](#decision-logic)
- [Recall and routine learning](#recall-and-routine-learning)
- [The dashboard](#the-dashboard)
- [Repository layout](#repository-layout)
- [Quickstart on a laptop](#quickstart-on-a-laptop)
- [Demo mode](#demo-mode)
- [Training the model](#training-the-model)
- [Running on the Jetson Orin](#running-on-the-jetson-orin)
- [Docker image](#docker-image)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)

---

## What it does

A USB camera mounted on the Jetson Orin case points down at a desk. The backend runs YOLOv8-nano on each frame, counts and classifies what it sees, and applies two rules:

1. **Clutter alert.** When the number of detected objects crosses a threshold, the workspace is flagged as cluttered, then overloaded.
2. **Missing essential item.** The user marks classes such as `Keys`, `Mobile phone`, and `Wallet` as essential. When one of them was established on the desk and then disappears for several consecutive frames, the system raises an alert and can send an email.

Both decisions are exposed over a REST API, logged to SQLite, and drawn onto the annotated video frame.

---

## Figures

Six visuals, all generated from the repository rather than drawn by hand.

| Figure | What it shows |
| --- | --- |
| [`dashboard-monitor.png`](docs/img/dashboard-monitor.png) | The Monitor view running: live feed, verdict, essential-item states, decision log |
| [`dashboard-memory.png`](docs/img/dashboard-memory.png) | The Memory view: a question answered, today's summary, the routine chart |
| [`intervals.png`](docs/img/intervals.png) | One day stored as presence intervals, which is the shape Project 2 reasons over |
| [`routine.png`](docs/img/routine.png) | The routine model itself: hourly presence probability per item |
| [`coverage.png`](docs/img/coverage.png) | Which hours have enough observed days to be judged, and which are left alone |
| [`latency.png`](docs/img/latency.png) | End-to-end query latency against the four-second target |

The four plots are produced by `scripts/make_readme_plots.py`, which reads a
SmartDesk database and runs the real `RoutineModel` and `QueryCatalog` over it.
No value in any figure is hard-coded.

**What the committed figures are drawn from.** The plots in this README come
from the seeded development history in `data/readme.db`, not from a logged
desk, because the Jetson has not yet run continuously for long enough to
produce weeks of real observations. Every figure is stamped along its bottom
edge with the database it came from, how many days it spans and how many hours
were observed, so a plot cannot be read as claiming more than its data
supports. The analysis is real; the desk behind it is synthetic.

Regenerating them against real history is one command:

```bash
# seeded history, what is committed here
python3 scripts/seed_history.py --days 21 --db data/readme.db
SMARTDESK_INFERENCE_INTERVAL=60.0 python3 scripts/make_readme_plots.py --db data/readme.db

# real history, once the Jetson has been logging
python3 scripts/make_readme_plots.py --db data/smartdesk.db
```

The stamp on each figure changes with it, so the provenance line always
describes the data actually plotted.

---

## Architecture

```
            ┌──────────────────────── Jetson Orin ────────────────────────┐
            │                                                             │
 USB cam ──►│  pipeline.py        detector.py         rules.py            │
            │  camera thread  ──►  YOLOv8-nano   ──►  DecisionEngine      │
            │       │              (TensorRT)         ├─ clutter rule     │
            │       │                                 └─ missing-item rule│
            │       │                                         │           │
            │       ▼                                         ▼           │
            │  annotated JPEG                          database.py        │
            │       │                                   (SQLite)          │
            │       │                                         │           │
            │       │                                  notifier.py        │
            │       │                                   (SMTP email)      │
            │       ▼                                         │           │
            │  ┌──────────────── main.py (FastAPI) ────────────┘          │
            │  │  /health  /status  /frame  /analyze                      │
            │  │  /alerts  /stats   /settings                             │
            │  │                                                          │
            │  │  /  →  static/index.html  (the dashboard)                │
            └──┼──────────────────────────────────────────────────────────┘
               │  HTTP over the local network
               ▼
         Browser on a laptop or phone
```

The dashboard is served by the backend itself rather than from a separate
dev server. That keeps it same-origin with the API, so there is no CORS to
configure at demo time, and it ships inside the same Docker image: one
thing to start on the Jetson instead of two.

The decision layer (`rules.py`) has no dependency on the camera or the model. It takes a list of class labels and returns a decision. That separation is what makes it unit-testable without hardware, and `tests/test_rules.py` exercises every branch.

---

## Decision logic

### Rule 1: clutter

| Objects detected | Level | Severity |
|---|---|---|
| 0 to 7 | `CLEAR` | none |
| 8 to 10 | `CLUTTERED` | warning |
| 11 or more | `OVERLOADED` | critical |

An alert fires only when the level gets *worse*, not on every frame at the same level, so sitting at 9 objects for an hour produces one alert rather than thousands.

### Rule 2: missing essential item

Each essential item moves through three states:

```
  UNKNOWN ──(seen 5 frames in a row)──► PRESENT ──(absent >5 frames)──► MISSING
     ▲                                     ▲                               │
     └───────────── reset ─────────────────┴──────(seen again)─────────────┘
```

An item starts `UNKNOWN` and stays there until it has been seen for `SMARTDESK_PRESENCE_FRAMES` consecutive frames. This matters: the system will not claim your keys are missing if it never established that they were there.

### How uncertainty is handled

Three mechanisms, because detection on a real desk is noisy:

1. **Confidence banding.** Detections at or above `SMARTDESK_CONFIDENCE` (0.50) drive decisions. Detections between `SMARTDESK_REVIEW_CONFIDENCE` (0.30) and that threshold are returned to the dashboard as `uncertain_count` and drawn in grey, but never counted and never used to trigger a rule.
2. **Consecutive-frame requirements.** A hand passing over the desk hides the keys for two or three frames. Because a `MISSING` verdict needs more than 5 consecutive absent frames, that occlusion produces no alert, and the item holds its last known state rather than flipping.
3. **Cooldowns.** `SMARTDESK_ALERT_COOLDOWN` (60s) stops one real event from producing a stream of duplicate alerts and emails.

---

## Recall and routine learning

### What gets stored

Project 1 logged one row per inference pass. That is the right record of what the detector saw, and the wrong shape for asking questions: at five frames a second it is millions of rows a day, and "when did I last have my keys" becomes a scan.

Project 2 adds **presence intervals**, one row per continuous stretch an item was on the desk. A day that produced 400,000 frame rows produces perhaps thirty intervals, and the recall questions read straight off them.

![One day of presence intervals: nine items as horizontal bars across a 24-hour axis, 48 rows in total for the day.](docs/img/intervals.png)

Intervals are debounced separately from the essential-item rule, because they cover all 22 classes and the detector flickers. An item must be seen for three consecutive frames before an interval opens and missed for five before it closes, and the interval is back-dated to when the item was actually first and last seen rather than to when the streak completed.

### The routine model

For each item and each hour of the day, the model estimates how often that item is on the desk. Three things it gets right that a naive version would not:

![Hourly presence probability for four items across 24 hours, with the hours that had too little camera coverage shaded out.](docs/img/routine.png)

**Downtime is not absence.** An hour the Jetson spent switched off is missing data. Counting it as an empty desk would teach the model that your laptop disappears whenever you unplug the device. Coverage comes from the frame log, and an hour below the coverage floor is excluded from both numerator and denominator.

![Days observed at each hour of the day, with a five-day minimum marked. Hours below it are drawn in grey and get no probability.](docs/img/coverage.png)

**Coverage uses both count and span.** How many frames an hour holds says whether it was sampled enough to mean anything; how far apart the first and last are says how much of the hour those samples cover. Using the count alone breaks whenever the real capture rate differs from the configured one.

**Local time, not UTC.** "My laptop is normally here by 9am" means 9am where you are. The container runs in UTC, so `SMARTDESK_TIMEZONE` must be set or every learned pattern shifts by your offset.

Patterns are pooled across all days rather than split by weekday. Keying on (item, weekday, hour) sounds better but is not supportable: a month of logging gives four observations per weekday-hour cell, where pooling gives about thirty per hour. The per-weekday split is future work.

The model is cached and rebuilt on demand when stale. There is no scheduler, which is one fewer dependency and one fewer thing to fail unattended.

### Asking questions

No model writes a query. Ever.

```
question → intent classification → validation → parameterized SQL → template → optional rephrasing
```

Five supported intents: `last_seen`, `presence_over_period`, `missing_frequency`, `clutter_summary`, `unusual_today`.

**Three layers, cheapest first, each falling through to the next:**

**1. Keyword matching.** Deterministic and instant. A confident match ends it, so common questions never touch a model at all, which matters on a device that is also running object detection.

**2. Sentence embeddings (Hugging Face), optional.** `sentence-transformers/all-MiniLM-L6-v2`, about 90 MB. Each intent carries example phrasings, embedded once at startup; a question is embedded and matched by cosine similarity. Install with `pip install -r requirements-embeddings.txt`; it is kept out of the main requirements because it pulls torch in, and everything works without it.

This is the interesting choice. The job is putting a question into one of five buckets, which is a classification problem, and a 3B generative model is a strange tool for it: it must be told the output format, it can ignore that format, it needs several gigabytes beside YOLOv8, and it can name an intent that does not exist. An embedding model picks from a fixed index, so there is no format to get wrong and no intent to invent. `POST /embeddings/explain` shows which example phrasings a question matched and how closely, which a generative classifier cannot tell you.

**3. Ollama**, for anything the first two are unsure about. Whatever it returns is validated against the allowed intents and the observed items: an invented intent is rejected, an unseen item dropped, a string where a number belongs ignored, a confidence out of range clamped.

If nothing clears `SMARTDESK_INTENT_CONFIDENCE`, the system says what it can answer rather than guessing.

Any layer can be absent. With neither model available the keyword layer still answers what it recognises. `GET /llm/status` reports which are live.

### Answers

Templated from the query result first, then optionally reworded by the model. That order matters: the template is built from the numbers, so it is true by construction, and the model is rephrasing a correct sentence rather than deciding what is correct.

A rewording is only shown if it keeps every number and the item name from the template. A small quantized model under memory pressure will occasionally return something unrelated or quietly change a figure, and either would turn a correct answer into a confident wrong one. Each answer reports whether it came out of the template or the model.

### The daily digest

`GET /digest` summarises the day: what was on the desk, what was forgotten, how the clutter moved.

It is assembled from the routine model and the query catalog rather than analysing anything itself. Nothing in it touches the database directly, so a digest can never disagree with what `/ask` says about the same day.

**Answers are templated first, then optionally reworded.** The template is built from the query result, so it is always true; the model is rephrasing a correct sentence, not deciding what is correct. If Ollama is unreachable, out of memory, or slow, the template is what the user sees and nothing breaks. `GET /llm/status` reports which path is live.

### Routine deviation

Project 1's rules were configured: you picked a number and the system fired when the count crossed it. This one is learned, so the same code behaves differently on different desks without anyone tuning it.

An alert fires only when the item is normally present in this hour above `SMARTDESK_DEVIATION_MIN_PROBABILITY`, that probability rests on at least `SMARTDESK_ROUTINE_MIN_SAMPLES` observed day-hours, the current hour has real coverage, the item has not been seen at all this hour, and nothing fired for it within the cooldown.

The coverage condition is what stops every alert firing at once after a reboot. The cooldown is what stops one genuine absence firing every five minutes.

---

## Evaluation

`scripts/evaluate.py` produces the numbers the proposal commits to.

```bash
python3 scripts/evaluate.py --db data/dev.db --timezone America/New_York
```

![End-to-end latency of the five queries on a log scale, the slowest at 1.45 milliseconds against a 4,000 millisecond target.](docs/img/latency.png)

Four measurements, reported separately because they fail for different reasons:

| | Target | Where |
|---|---|---|
| Intent classification accuracy | above 85% | 62 hand-labelled questions in `tests/data/intent_testset.json` |
| Correct declines | the 12 cases that should be refused | same set |
| Routine-model precision | high; a false alarm costs more than a miss | holds out the most recent days |
| End-to-end query latency | under 4 seconds | five representative questions |

Run it per layer to see what each one buys:

```bash
python3 scripts/evaluate.py --layers keywords
python3 scripts/evaluate.py --layers keywords,embeddings
python3 scripts/evaluate.py --layers keywords,embeddings,llm
```

**On reading the intent number honestly.** The keyword patterns and the test set were written by the same author, so a near-perfect keyword-only score measures coverage of anticipated phrasings, not generalisation. The script prints that caveat itself when it detects the situation. The embedding layer exists for phrasings nobody wrote a pattern for, and the system is best judged on questions neither the patterns nor the test set anticipated.

**On the routine precision number.** Section 5 of the proposal calls for comparison against manually reviewed observations. Short of that, the script uses a stated proxy: an item that reappears later the same day is counted as a false alarm, one that never reappears as a real absence. It says so in its output rather than presenting the proxy as human review.

---

## The dashboard

Open `http://<jetson-ip>:8000/` once the service is running.

Two views, switched in the top bar. **Monitor** is dark because it shows what
is happening now. **Memory** is on paper because it is about what has already
happened.

### Monitor

The left is an instrument panel: the live annotated feed, the current verdict
in a colour field sized to be read from the back of a room, and the state of
each essential item. The right is a logbook: every decision the system made,
newest first, each with the evidence that produced it, plus the object counts
by category and the summary statistics.

The feed is an **MJPEG stream**. Project 1 fetched a fresh JPEG every 350ms,
a new request and round trip per frame, which is where the visible stutter
came from. One multipart response the browser holds open is smoother and
cheaper, and an `<img>` consumes it with no JavaScript driving it. The stream
is torn down when the view is hidden so it does not hold a worker open behind
the Memory view.

### Memory

**Ask** takes typed questions and answers them, with the rows behind the
answer expandable underneath and a line saying how it was produced: which
layer understood the question, at what confidence, and whether the wording
came from the template or the model.

**What's normal** charts an item's learned presence across the hours of the
day, with today drawn over it. The bars are a share of days, the ticks a
share of the hour, drawn as different marks because they are different
measures and matching bars would imply they are comparable. Hours resting on
too little history are hatched rather than hidden, and the current hour is
banded. An hour that has not happened yet carries no mark at all: showing it
as zero would read as "absent" when it means "not yet", which is the same
mistake as counting downtime as an empty desk. "See the numbers" opens the
table for anyone who would rather read it than look at it.

**Today** is the digest, and **Out of the ordinary** lists routine
deviations with the evidence behind each.

**Reading the state field.** It shows one verdict, in priority order: a
missing essential item outranks clutter, because it is the more urgent
thing. Green is clear, amber cluttered, red either overloaded or an item
gone.

**The tally strip** below it shows the object count as discrete marks
rather than a dial, because the thing being measured is a count of
discrete objects. The notch marks where the clutter threshold sits.

**Settings** change thresholds and the essential-items list live, with no
restart. The panel lists the loaded model's class names, since an
essential item whose spelling does not match a class will silently never
fire.

**Upload mode** runs the same model and the same rules against a still
image. Uploading a sequence replays a scenario without a camera, which is
useful for testing the missing-item rule.

The page is one self-contained file at `static/index.html`: no build step,
no `node_modules`, nothing to install on the Jetson.

To run the dashboard from your laptop against a remote Jetson instead of
serving it from the device, append the API address:

```
file:///path/to/static/index.html?api=http://<jetson-ip>:8000
```

---

## Repository layout

```
smartdesk-backend/
├── app/
│   ├── config.py       Settings, all overridable by environment variable
│   ├── database.py     SQLite schema, frame log, alert log, statistics
│   ├── detector.py     YOLOv8 wrapper (.pt or TensorRT .engine), annotation
│   ├── rules.py        The decision engine. Both rules live here.
│   ├── notifier.py     SMTP email on a background thread
│   ├── pipeline.py     Camera worker thread, ties the pieces together
│   ├── intervals.py    Debounced presence-interval tracking (project 2)
│   ├── routines.py     Hour-of-day presence model with coverage (project 2)
│   ├── deviation.py    The learned deviation decision (project 2)
│   ├── queries.py      Five parameterized queries, the only SQL path (project 2)
│   ├── nlu.py          Intent classification, validation, fallback (project 2)
│   ├── answers.py      Templated answers, guarded rephrasing (project 2)
│   ├── embeddings.py   Hugging Face intent classification (project 2)
│   ├── digest.py       The daily summary (project 2)
│   └── main.py         FastAPI app, endpoints, serves the dashboard
├── static/
│   └── index.html      The dashboard. One file, no build step.
├── train/
│   ├── download_dataset.py   Pull Study Desk Items from Roboflow
│   └── train.py              Fine-tune YOLOv8-nano, report metrics
├── scripts/
│   ├── export_tensorrt.py    Build the .engine (run on the Jetson)
│   ├── demo_mode.py          Run everything with a simulated desk
│   ├── seed_history.py       Synthetic history for development (project 2)
│   └── evaluate.py           Produces the proposal's metrics (project 2)
├── tests/
│   ├── test_rules.py         Decision rules in isolation
│   ├── test_pipeline.py      End-to-end with a stubbed detector
│   ├── test_frontend.py      Dashboard serving and warming-up behaviour
│   ├── test_intervals.py     Debounce, back-dating, crash recovery
│   ├── test_routines.py      Coverage, timezone, reliability thresholds
│   ├── test_nlu.py           The validation boundary and the fallback path
│   ├── test_queries.py       Query results, templates, deviation rule
│   └── test_digest.py        Digest, and the embedding layer's wiring
├── Dockerfile
├── requirements.txt
├── environment.yml
└── .env.example
```

---

## Quickstart on a laptop

Useful for development before the Jetson is set up. Runs on CPU, no camera needed.

```bash
git clone https://github.com/KHUSHI0809/smartdesk-backend.git
cd smartdesk-backend

conda env create -f environment.yml
conda activate smartdesk

cp .env.example .env
# edit .env: set SMARTDESK_CAMERA_ENABLED=false to run in upload-only mode

uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 for the dashboard, or `/docs` for the interactive API.

Without a trained model the service still boots; `/health` reports `model_ready: false` and the dashboard says so rather than sitting blank. Once you have `models/best.pt`, restart and it loads.

---

## Development without weeks of data

The routine model cannot be built or tested until weeks of observations
exist. `scripts/seed_history.py` fabricates a plausible history so the model,
the queries and the dashboard can be developed before real data accumulates.

```bash
python3 scripts/seed_history.py --days 21 --db data/dev.db --timezone America/New_York
```

Then run against it, telling the service what each synthetic row stands for:

```bash
SMARTDESK_DB_PATH=data/dev.db \
SMARTDESK_INFERENCE_INTERVAL=60 \
SMARTDESK_TIMEZONE=America/New_York \
SMARTDESK_CAMERA_ENABLED=false \
uvicorn app.main:app --port 8000
```

The generated day has a shape: a laptop and mouse arrive in the morning and
stay, keys and a phone come and go, a water bottle appears in the afternoon.
Weekends are quieter, and random gaps simulate the device being switched off
so the coverage logic is exercised rather than handed a perfect record.

**This is a development tool, not a demonstration one.** The claim behind the
routine feature is that it learned your actual habits, and a grader is
entitled to ask. The script refuses to write to `smartdesk.db`; keep
synthetic data in `dev.db` and demonstrate from real observations.

---

## Demo mode

The Jetson with a camera is the real thing. This is for the times it is not
to hand: building the dashboard before the hardware is set up, and as a
fallback if the camera misbehaves in front of an audience.

```bash
python3 scripts/demo_mode.py
```

Then open http://localhost:8000.

It swaps the detector for one that plays a scripted desk scenario: a clear
desk fills up, crosses the clutter threshold, keys and phone arrive, the
keys are taken, the desk is tidied. Everything downstream is real. The same
decision rules run, the same rows are written to SQLite, the same alerts
appear in the log. Only the detections are synthetic.

---

## Training the model

**Do this in Google Colab, not on the Jetson.** The Orin is an inference device; training 1,208 images on it is slow and it will thermal throttle.

```bash
# 1. Get the dataset (free Roboflow key from app.roboflow.com)
python train/download_dataset.py --api-key YOUR_KEY

# 2. Fine-tune
python train/train.py \
    --data datasets/study-desk-items-1/data.yaml \
    --epochs 100 \
    --device 0
```

Dataset: [Study Desk Items](https://universe.roboflow.com/ml-project-cgiwz/study-desk-items-mj9y1), 1,208 images, 22 classes, CC BY 4.0.

Augmentation is turned up in `train.py` (rotation, HSV jitter, random erasing) because the dataset is small. Random erasing in particular approximates the partial occlusion the camera will see in practice.

The script prints mAP@0.5, mAP@0.5:0.95, precision, recall, and a per-class breakdown. The per-class numbers for `Keys`, `Mobile phone`, and `Wallet` are the ones that matter, since those classes drive the alerts.

Output: `runs/detect/smartdesk/weights/best.pt`. Copy it to the Jetson as `models/best.pt`.

---

## Running on the Jetson Orin

### 1. Check your JetPack version

```bash
cat /etc/nv_tegra_release
```

`R36` means JetPack 6, `R35` means JetPack 5. If you are on JetPack 5, change the base image tag in the Dockerfile to `latest-jetson-jetpack5`.

### 2. Copy the trained weights over

```bash
scp best.pt khushi@<jetson-ip>:~/smartdesk-backend/models/best.pt
```

### 3. Export to TensorRT (on the Jetson)

A TensorRT engine is compiled for the exact GPU and TensorRT version of the machine that built it, so this step cannot be done in Colab.

```bash
python3 scripts/export_tensorrt.py --weights models/best.pt --half
```

First build takes a few minutes. Produces `models/best.engine`. FP16 (`--half`) roughly doubles throughput on Orin with negligible accuracy loss.

### 4. Build and run the container

```bash
sudo docker build -t smartdesk-backend:1.0 .

sudo docker run --rm -it \
  --runtime nvidia \
  --device /dev/video0:/dev/video0 \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  --env-file .env \
  smartdesk-backend:1.0
```

With `.env` set to:

```
SMARTDESK_MODEL_PATH=models/best.engine
SMARTDESK_DEVICE=0
```

### 5. Verify

Open `http://<jetson-ip>:8000/` from any machine on the same network. The
dashboard should show the live feed with boxes drawn and a verdict in the
state field.

Check the class names the model actually loaded, because an essential item
whose spelling does not match one will silently never fire:

```bash
curl http://<jetson-ip>:8000/health
```

The dashboard also prints that list under Settings.

---

## Docker image

**Base image: `ultralytics/ultralytics:latest-jetson-jetpack6`**

The official Ultralytics Jetson image for JetPack 6 (L4T r36.x). It ships CUDA, cuDNN, TensorRT, and arm64 CUDA-enabled builds of PyTorch and torchvision.

This base was chosen deliberately. The common Jetson failure is to start from a plain `python:3.10` image and `pip install torch`, which pulls an x86 wheel with no CUDA support and silently runs everything on CPU at a few frames per second. Building on the Ultralytics Jetson image avoids that entirely.

**Built image: `smartdesk-backend:1.0`**

---

## API reference

### Project 2

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Ask a question in plain English |
| `POST` | `/embeddings/explain` | Which example phrasings a question matched, with scores |
| `GET` | `/digest` | Today, summarised from the routine and query components |
| `GET` | `/ask/examples` | Supported question types and observed items |
| `GET` | `/routine` | Learned hour-of-day profile for every item |
| `GET` | `/routine/{item}` | One item's profile, with today drawn against it |
| `POST` | `/routine/rebuild` | Force a rebuild instead of waiting for the cache |
| `GET` | `/anomalies` | Routine deviations, separate from threshold alerts |
| `GET` | `/intervals/{item}` | Raw presence intervals, the evidence behind answers |
| `GET` | `/llm/status` | Which understanding layers are live, and the fallback |

### Project 1

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | The dashboard |
| `GET` | `/stream` | Annotated feed as MJPEG |
| `GET` | `/health` | Model and camera status, loaded class names |
| `GET` | `/status` | Current clutter level, object count, per-item states, buffer fill |
| `GET` | `/frame` | Latest annotated frame as JPEG |
| `POST` | `/analyze` | Run detection and rules on an uploaded image |
| `GET` | `/alerts?limit=50` | Alert history, newest first, with evidence |
| `GET` | `/stats` | Totals, alerts by type, average object count last hour |
| `GET` | `/settings` | Current configuration |
| `PUT` | `/settings` | Change thresholds or essential items without restarting |
| `POST` | `/engine/reset` | Clear the rolling buffer and item states |
| `POST` | `/notifications/test` | Send a test email to verify SMTP |

Full interactive documentation at `/docs` when the service is running.

### Example

```bash
# Raise the clutter threshold and change which items are essential
curl -X PUT http://<jetson-ip>:8000/settings \
  -H "Content-Type: application/json" \
  -d '{"clutter_warning_threshold": 10, "essential_items": ["Keys", "Wallet", "Glasses"]}'
```

Essential item names must match the trained model's class names exactly. `GET /health` returns the list of classes the loaded model knows.

---

## Configuration

Every setting is an environment variable; see `.env.example` for the annotated list. The ones that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `SMARTDESK_MODEL_PATH` | `models/best.pt` | Weights or TensorRT engine |
| `SMARTDESK_DEVICE` | `cpu` | `0` for the Jetson GPU |
| `SMARTDESK_CONFIDENCE` | `0.50` | Threshold for acting on a detection |
| `SMARTDESK_REVIEW_CONFIDENCE` | `0.30` | Floor of the uncertain band |
| `SMARTDESK_CLUTTER_WARNING` | `8` | Objects before the desk is cluttered |
| `SMARTDESK_CLUTTER_ALERT` | `11` | Objects before it is overloaded |
| `SMARTDESK_ESSENTIAL_ITEMS` | `Keys,Mobile phone,Wallet` | Items the missing rule watches |
| `SMARTDESK_MISSING_FRAMES` | `5` | Consecutive absent frames before an alert |
| `SMARTDESK_EMAIL_ENABLED` | `false` | Turn SMTP notifications on |

Gmail requires an [App Password](https://myaccount.google.com/apppasswords), not your account password.

---

## Tests

```bash
pytest -v
```

130 tests.

**Project 1**

- `test_rules.py` covers both threshold rules: state transitions, uncertainty handling, cooldowns, runtime reconfiguration.
- `test_pipeline.py` runs frame → detections → rules → SQLite → alert row against a stubbed detector.
- `test_frontend.py` checks the dashboard is served and every endpoint it calls exists.

**Project 2**

- `test_intervals.py` is mostly about what the tracker refuses to do: open an interval on one sighting, close one on a single dropped frame, or lose the true start and end times to debounce lag. Includes crash recovery.
- `test_routines.py` checks the arithmetic against known inputs, and the cases that matter most: unobserved hours must not count as absence, thinly covered hours are excluded, sparse history is marked unreliable, and a timezone change moves the learned peaks.
- `test_nlu.py` is the trust boundary. The model's outputs are supplied directly, including the malformed ones a real model produces under load: invented intents, SQL in the intent field, unknown items, strings where numbers belong, absurd periods, no JSON at all. Also covers the fallback, including that a confident keyword match never wakes the model and that recall survives Ollama being dead.
- `test_queries.py` checks every number in every answer against a seeded database, and the deviation rule's five conditions.
- `test_digest.py` checks the digest reports what the components say, counts only today, and agrees with the same query asked through `/ask`. Also that the embedding layer is consulted in the right order and that its absence changes nothing.

No camera, no GPU, no model weights, no Ollama, no Hugging Face download. The whole suite runs on a laptop in about a minute.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/health` shows `model_ready: false` | No weights at `SMARTDESK_MODEL_PATH` | Train a model, or point the variable at an existing `.pt` |
| Camera will not open in Docker | Device not passed through | Add `--device /dev/video0:/dev/video0` to `docker run` |
| Inference is slow (~2 FPS) | Running on CPU | Set `SMARTDESK_DEVICE=0`, confirm `--runtime nvidia`, export to TensorRT |
| `.engine` fails to load | Engine built on different hardware or TensorRT version | Re-run `export_tensorrt.py` on the Jetson itself |
| Missing-item alert never fires | Item never reached `PRESENT` | Check the class name matches `/health` classes exactly, and that it is visible for 5 straight frames |
| Alerts fire constantly | Threshold too low for your desk | Raise the cluttered threshold in the dashboard's Settings panel |
| Dashboard says "offline" | Backend not reachable from the browser | Check the service is running and the IP is right; `--host 0.0.0.0` is already the default |
| Dashboard loads but the feed stays blank | Camera not streaming | Check `/health` for `camera_running`; confirm `--device /dev/video0` was passed to `docker run` |
| Learned peaks are at the wrong time of day | `SMARTDESK_TIMEZONE` unset, so the model is built in UTC | Set it and `POST /routine/rebuild` |
| `/ask` always declines | No history yet, so no known items to match against | Check `GET /ask/examples`; the model needs observed intervals before item names resolve |
| Answers work but never sound natural | Ollama unreachable, so templates are being used | `GET /llm/status`; the container needs `--network host` to reach Ollama on the Jetson |
| No routine alerts ever fire | Not enough observed day-hours | `GET /routine` and check `samples` against `min_samples_required` |
| Routine alerts fire right after a reboot | Should not happen; coverage gating prevents it | If it does, raise `SMARTDESK_MIN_HOUR_COVERAGE` |
| Logging stops when you close MobaXterm | Container is attached to the terminal | Run it with `-d --restart unless-stopped` instead of `-it --rm` |
| Email never arrives | Gmail blocking the login | Use an App Password; test with `POST /notifications/test` |

---

## License and attribution

Dataset: [Study Desk Items](https://universe.roboflow.com/ml-project-cgiwz/study-desk-items-mj9y1) by ML Project, CC BY 4.0, via Roboflow Universe.
Model: YOLOv8 by Ultralytics (AGPL-3.0).
