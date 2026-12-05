# Project Context — Peninsular Malaysia & Singapore Airspace Anomaly Radar

Technical source of truth for this repository (architecture, locked schemas, decisions, and status).

## Architecture (6 core files)
1. `ingest.py` — `asyncio` + `httpx` adsb.fi poll every 5s (250 nm around 3.11°N 101.63°E, no API key) -> SQLite `radar.db` (`positions`, WAL mode). Aircraft only.
2. `features.py` — track splitting (180s gap), uniform 15s resampling (linear + sin/cos heading), 20-step sliding windows of relative motion deltas -> `windows.npz`.
3. `train_colab.ipynb` — PyTorch GRU autoencoder (41,045 params, 16-dim bottleneck, normalisation + MSE baked into graph) -> `trajectory_ae.onnx` + `model_meta.json`.
4. `infer.py` — live 15s CPU batch inference via `onnxruntime` (~2.2 ms median for a 65-aircraft batch), bounded `deque(maxlen=120)` ring buffers sharing `split_tracks()` + `resample()` + `to_features()` from `features.py`, plus stdlib localhost HTTP server on `:8000` (`/` and `/api/state`).
5. `hud.html` — single-file dark tactical radar (MapLibre GL JS + Deck.gl via CDN, no Node/React build), live view + `?anomaly_id=N&replay=1` 12s zoom-out animation.
6. `clipper.py` — Playwright headless `1080x1920` + `ffmpeg` watcher burning a 2-line hook banner into 9:16 H.264 MP4s (`exports/`), rate-limited (`MAX_PER_HOUR=3`, `-threads 2`, `MAX_CLIPS=50` disk cap).

## Locked SQLite Schemas (`radar.db`, WAL mode)
- **`positions`:** `ts INTEGER`, `entity_id TEXT` (ICAO hex), `type TEXT` (`'aircraft'`), `lat REAL`, `lon REAL`, `alt_ft REAL`, `speed_kt REAL`, `heading_deg REAL`, `callsign TEXT`, `PRIMARY KEY (entity_id, ts)`, `INDEX idx_positions_ts(ts)`. Never change the columns: the existing 3M+ row `radar.db` must stay readable without migration. Older databases also hold legacy non-aircraft rows, so `features.py` and `infer.py` must keep their `WHERE type = 'aircraft'` filters.
- **`anomalies`:** `id INTEGER PK`, `detected_ts INTEGER`, `entity_id TEXT`, `callsign TEXT`, `score REAL`, `threshold REAL`, `cum_turn_deg REAL`, `reason TEXT` (`'holding_loop'|'ae_anomaly'`), `lat REAL`, `lon REAL`, `alt_ft REAL`, `speed_kt REAL`, `actual_path TEXT` (JSON 21 `[lat,lon]`), `expected_path TEXT` (JSON 21 `[lat,lon]`), `clipped INTEGER DEFAULT 0` (`-1` skipped, `0` pending, `1` clipped).

## Key Engineering Decisions
- **Aircraft-only scope:** one feed (ADS-B via adsb.fi), one motion physics, one autoencoder. `type` stays in the schema for compatibility, and every reader filters on `type = 'aircraft'`.
- **Zero train/serve skew:** `infer.py` imports `split_tracks()`, `resample()`, and `to_features()` directly from `features.py`. Initial unresampled serving caused 81% false alarms on radar dropouts; shared resampling eliminated them completely.
- **Zero leakage split:** Train/val/test split 80/10/10 by `track_id` (not random windows, which overlap 75%). Normalisation stats computed on `train` only and frozen inside `trajectory_ae.onnx`.
- **Sentinel handling:** ADS-B `alt_baro: "ground"` -> `0.0`, missing -> `NULL`; `ts` = API `now - seen_pos` (true observation time, not poll time).
- **Failure isolation:** `poll_aircraft()` catches network/HTTP errors, bad JSON, odd payload shapes, and SQLite errors per poll, logs them, and retries 5s later. Nothing accumulates between polls, so memory stays bounded.
- **Secrets hygiene:** no API keys required (adsb.fi open data); `radar.db*`, `windows.npz`, `sample.json`, `exports/`, and `.venv/` gitignored.

## Model Metrics (v2, current `model_meta.json`)
- Data: 4.4 days (2026-11-28 -> 2026-12-03), 3.03M ADS-B pings from 1,983 aircraft -> 239,277 windows (11,409 tracks); split 191,353 / 24,237 / 22,821 + 866 held-out `|turn| > 90°` windows.
- `params`: 41,045 | `threshold` (99th pct val): `0.1834` | `test_fpr`: `1.06%` (243/22,821)
- `weird_recall`: `99.65%` (863/866) | normal median `0.0091` vs weird median `2.22` (244× separation)
- `max |onnx - torch|`: `6.3e-8` | CPU batch latency (i7-8565U): `2.2 ms` median / `2.3 ms` p95 for 65 aircraft
- v1 baseline (~13h, 19,223 windows): threshold `0.6651`, test_fpr `1.87%`, recall `100%` (23/23), 172× separation.

## Status
- 2026-12-05: v2 retrain (4.4 days) shipped as `trajectory_ae.onnx` + `model_meta.json`; metrics re-derived locally from `windows.npz`. Repo trimmed to aircraft-only ingest with the `positions` schema unchanged. Next: review diff, commit, push the public repo.
