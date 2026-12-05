# Peninsular Malaysia & Singapore Airspace Anomaly Radar

A local, zero-cloud-cost (**RM0**) real-time trajectory anomaly detection pipeline for live airspace over Peninsular Malaysia and Singapore.

It ingests live ADS-B aircraft telemetry into SQLite, detects abnormal flight maneuvers (holding loops, sharp orbits, trajectory deviations) in **< 5 ms on CPU** using a compact 41k-parameter GRU autoencoder exported to ONNX, visualizes **Actual vs. AI-Expected** paths on a dark-mode tactical radar HUD, and automatically records 12-second **9:16 vertical MP4 clips** when major anomalies trigger.

<img width="1886" height="956" alt="swash-2026-12-05_19:02:52" src="https://github.com/user-attachments/assets/4a7b10df-ea00-4fe1-b46b-4d3bf0b4dcec" />

---

## Architecture

```text
adsb.fi (5s poll) ──▶ ingest.py ──▶ radar.db (SQLite WAL) ──▶ infer.py (ONNX CPU, 15s tick)
                                      │  positions             │  + localhost:8000 HUD API
                                      │                        ▼
                                 features.py               anomalies table
                                      │                        │
                                 windows.npz                   ├──▶ hud.html (MapLibre + Deck.gl)
                                      │                        └──▶ clipper.py (Playwright + ffmpeg)
                              train_colab.ipynb                           │
                                      │                                   ▼
                              trajectory_ae.onnx ──▶ infer.py        exports/*.mp4 (1080×1920)
```

### Strictly 6 Core Files

| File | Role |
| :--- | :--- |
| [`ingest.py`](ingest.py) | Async collector polling live aircraft from `adsb.fi` every 5s (250 nm around Petaling Jaya, no API key) into SQLite. A failed poll (network error, malformed payload, locked DB) is logged and retried, never fatal. |
| [`features.py`](features.py) | Splits raw tracks on >180s gaps, resamples onto a uniform 15s grid (linear + sin/cos heading interpolation), and outputs 20-step (5-min) relative motion delta windows `(N, 20, 5)` to `windows.npz`. |
| [`train_colab.ipynb`](train_colab.ipynb) | Trains a 41,045-param PyTorch GRU autoencoder on normal baseline windows (split by `track_id` to prevent window-overlap leakage) and exports `trajectory_ae.onnx` with z-score scaling and MSE scoring baked inside the ONNX graph. |
| [`infer.py`](infer.py) | Runs `onnxruntime` CPU batch scoring every 15s over bounded in-memory ring buffers (`deque(maxlen=120)`), combining reconstruction MSE with a cumulative turn rule (`> 270°`), logging to `anomalies` and serving `hud.html` on `localhost:8000`. |
| [`hud.html`](hud.html) | Single-file dark tactical radar (MapLibre GL JS + Deck.gl via CDN, zero Node/React build). Dims normal traffic to 15% opacity and highlights anomalies with neon red actual trails vs. dashed cyan AI reconstructions. |
| [`clipper.py`](clipper.py) | Watches `anomalies` for major events (`≥ 330°` loops or `≥ 4×` MSE), captures a 12s mid-action 1080×1920 replay via headless Playwright + SwiftShader WebGL, burns a 2-line hook banner via `ffmpeg`, and caps disk usage (`MAX_CLIPS = 50`). |

---

## Model & Runtime Benchmarks (v2)

Trained on 4.4 days of live traffic (28 Nov – 3 Dec 2026): **3.03M ADS-B pings** from 1,983 aircraft → **239,277 airborne 5-minute windows**. Numbers come from [`model_meta.json`](model_meta.json) and the saved notebook outputs, re-checked locally against the committed ONNX model.

| Metric | Value |
| :--- | :--- |
| Model architecture | GRU Autoencoder (`hidden=64`, `latent=16`) — **41,045 params** (~207 KB ONNX) |
| Input window | `20 steps × 5 deltas` (`dlat`, `dlon`, `dalt`, `speed_kt`, `turn_rate` @ 15s grid) |
| Split (by track, 80/10/10) | 191,353 train / 24,237 val / 22,821 test windows + 866 held-out orbit windows |
| Anomaly threshold (99th pct val) | `0.1834` |
| Normal test false-positive rate | **`1.06%`** (243 / 22,821) |
| Held-out orbit recall (`\|turn\| > 90°`) | **`99.65%` (863/866)** — normal median MSE `0.0091` vs. anomaly median `2.22` (**244× separation**) |
| ONNX vs. PyTorch max diff | `6.3e-8` |
| CPU batch inference (65 aircraft) | **2.2 ms** median, 2.3 ms p95 (`onnxruntime` `CPUExecutionProvider`, Intel i7-8565U laptop) |
| Cloud / API cost | **RM0** (free public telemetry + local CPU inference + Colab batch training) |

**v1 → v2:** retraining on 12× more data (19,223 → 239,277 windows) brought test FPR from 1.87% down to 1.06%, right at the ~1% the 99th-percentile threshold targets, while orbit recall held above 99.6% on 37× more held-out orbits (23 → 866).

---

## Engineering Highlights & Lessons Learned

- **Caught and eliminated train/serve skew:** Initial live inference fed unresampled pings straight into a 21-slot buffer. Edge-of-radar dropouts (60–150s gaps) looked like 30+ km single-step "teleports," causing **81% false alarms (29/36)**. Reusing `split_tracks()` and `resample()` directly from `features.py` inside `infer.py` eliminated every gap false positive while preserving real holding loops (`CSC3909` 365°, `CSH885` 302°, `MAS157` 303°, `N29MT` 1,153° orbit).
- **Leakage-free evaluation without labels:** Windows from one track overlap 75%, so the split is by track, normalisation stats come from train only (frozen inside the ONNX graph), and every window with a single-step turn > 90° is held out as a free labelled "weird" test set.
- **Circular angle & figure-8 math:** Heading interpolation uses `sin`/`cos` so `359° → 1°` wraps through `0°` instead of `180°`, and cumulative turn sums `abs(turn_rate)` so figure-8 patrol orbits don't cancel left/right turns back to `0°`.
- **Decoupled SQLite WAL pipeline:** `ingest.py`, `infer.py`, and `clipper.py` run as independent processes sharing `radar.db` in WAL mode—restarting inference or clipping never drops a single incoming telemetry ping.
- **Bounded memory, CPU, and disk:** Active buffers cap at `deque(maxlen=120)` with 180s stale eviction; `clipper.py` enforces `MAX_PER_HOUR = 3`, `ffmpeg -threads 2`, 30s cooldowns, and a 50-clip (`~150 MB`) rolling cap.

---

## Quickstart

### 1. Install dependencies
Requires Python 3.12+ and `ffmpeg` (with `drawtext`/`DejaVuSans-Bold.ttf`). No API keys needed.

```bash
python3 -m venv .venv
source .venv/bin/activate        # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
playwright install chromium
```

### 2. Run the 3 live services (e.g. in separate `tmux` windows)
```bash
python3 ingest.py    # Window 0: poll live ADS-B into radar.db every 5s
python3 infer.py     # Window 1: score traffic every 15s + serve HUD at http://localhost:8000/
python3 clipper.py   # Window 2: auto-record 12s 9:16 vertical MP4s into exports/
```

Open `http://localhost:8000/` for the live tactical radar, or test a single clip manually:
```bash
python3 clipper.py --once 1
```

### 3. Retrain on your own collected data
```bash
python3 features.py   # generates windows.npz from radar.db
```
Upload `windows.npz` to `MyDrive/projects/radar/` on Google Drive and run `train_colab.ipynb` on a Colab T4 GPU to export a fresh `trajectory_ae.onnx` + `model_meta.json`.
