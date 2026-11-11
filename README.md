# SmartDesk

**AI-Powered Workspace Awareness System on NVIDIA Jetson Orin**

Khushi Shah · UMBC · Computer Vision + AI

SmartDesk watches a desk through a camera mounted on a Jetson Orin, detects the objects on it, and makes two decisions from those detections: whether the workspace has become too cluttered, and whether an item the user marked as essential has gone missing. It does not stop at bounding boxes; every frame produces a decision, and every decision is logged with the evidence behind it.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Decision logic](#decision-logic)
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

## The dashboard

Open `http://<jetson-ip>:8000/` once the service is running.

The layout splits along what the two halves actually are. The left is an
instrument panel: the live annotated feed, the current verdict in a colour
field sized to be read from the back of a room, and the state of each
essential item. The right is a logbook on paper: every decision the system
made, newest first, each with the evidence that produced it.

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
│   └── main.py         FastAPI app, endpoints, serves the dashboard
├── static/
│   └── index.html      The dashboard. One file, no build step.
├── train/
│   ├── download_dataset.py   Pull Study Desk Items from Roboflow
│   └── train.py              Fine-tune YOLOv8-nano, report metrics
├── scripts/
│   ├── export_tensorrt.py    Build the .engine (run on the Jetson)
│   └── demo_mode.py          Run everything with a simulated desk
├── tests/
│   ├── test_rules.py         Decision rules in isolation
│   ├── test_pipeline.py      End-to-end with a stubbed detector
│   └── test_frontend.py      Dashboard serving and warming-up behaviour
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

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | The dashboard |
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

30 tests.

- `test_rules.py` covers both decision rules in isolation: state transitions, the uncertainty handling, cooldown behaviour, and runtime reconfiguration.
- `test_pipeline.py` runs the full path (frame → detections → rules → SQLite → alert row) against a stubbed detector, including the missing-keys scenario.
- `test_frontend.py` checks the dashboard is served, that every endpoint it calls exists, and that an essential item which never appears does not hold the interface in a calibrating state.

They need no camera, no GPU, and no model weights, so they run on any laptop or in CI.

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
| Email never arrives | Gmail blocking the login | Use an App Password; test with `POST /notifications/test` |

---

## License and attribution

Dataset: [Study Desk Items](https://universe.roboflow.com/ml-project-cgiwz/study-desk-items-mj9y1) by ML Project, CC BY 4.0, via Roboflow Universe.
Model: YOLOv8 by Ultralytics (AGPL-3.0).
