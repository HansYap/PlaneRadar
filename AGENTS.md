# Agent Context — RM0 Airspace & Malacca Strait Anomaly Radar

Read this first. It is the single source of truth for any AI session (any model).
Update the **Status** and **Decisions** sections at the end of every session.

## Who I am
- Hans, Petaling Jaya, Malaysia. Master of AI grad, AI Platform Engineer intern (AWS, Terraform, CI/CD).
- **Beginner** at writing Python services from scratch. Explain simply, no jargon without a one-line definition.
- Goal: AI Platform / ML Infra / FDE roles in 9–12 months. Repo must survive technical interviews.
- Budget: **5–8 hrs/week, RM0**. Colab Pro for training only; everything else local CPU.
- Machine: CachyOS + Hyprland (Lua config, new `hyprctl dispatch 'hl.dsp...'` syntax), **fish** shell
  (use `source .venv/bin/activate.fish`). Collector runs in `tmux` session `radar`.

## Project (6 core files only)
1. `ingest.py` — adsb.fi poll (5s) + aisstream.io WebSocket -> `radar.db` table `positions`. **DONE**
2. `features.py` — tracks -> 15s grid -> 20-step windows of deltas. **NEXT**
3. `train_colab.ipynb` — sequence autoencoder, export `trajectory_ae.onnx` + 99th pct threshold.
4. `infer.py` — onnxruntime every 15s, `deque(maxlen=20)` buffers, MSE + kinematic rules -> `anomalies` table.
5. `hud.html` — MapLibre + Deck.gl via CDN, dark tactical map, no build step.
6. `clipper.py` — Playwright 1080x1920 + ffmpeg, 12s sped-up 9:16 clips into `exports/`.

## How to work with me (strict)
- **Mode "C-lite":** agent writes ~80% of each module; leaves 2–4 small `# TODO(you):` blanks
  (3–10 lines, with hints + expected output). Increase blanks each new file.
  If I say "hint" give a hint; "just fill it" = fill it.
- **Schema first:** confirm input/output schema (columns, types, shapes) before writing any file.
- One file at a time, modules ~80–120 lines. No giant scaffolds, no Docker/K8s/cloud.
- After code: give (1) exact run command, (2) one quick check on real output, (3) one break-it test.
  No long line-by-line essays.
- Keep commands short (long one-liners wrap in my terminal and break).
- Bounded memory, clean error handling, no over-engineering.

## Data schema — `positions` (SQLite, WAL mode)
`ts INTEGER` (unix s, observation time) · `entity_id TEXT` (ICAO hex / MMSI) · `type TEXT`
('aircraft'|'vessel') · `lat REAL` · `lon REAL` · `alt_ft REAL NULL` (ground=0) · `speed_kt REAL NULL`
· `heading_deg REAL NULL` · `callsign TEXT NULL` · PK `(entity_id, ts)`, `INSERT OR IGNORE`.

## Decisions so far
- AIS "not available" codes -> NULL: lat 91, lon 181, Sog 102.3, Cog 360. heading = Cog.
- AIS handshake is slow (~23s): `open_timeout=30`. Backoff 1->60s, reset only after real data.
- **Planes first.** Ships: sparse feed (74% of gaps > 3 min, 68% of rows at < 1 kt), cannot form
  15s/20-step windows. Ships later = rule-based only (dropout / loitering) or a separate model.
- Never train one model on planes + ships (different motion physics).
- API key in env var `AISSTREAM_KEY` (fish universal var), never in code.

## Data snapshot (2026-11-29, ~12h of collection)
- aircraft: ~217k rows, 639 planes, 97% of ping gaps <= 15s.
- vessel: ~24k rows, 980 ships, avg gap ~15 min.

## Status
- 2026-11-29: ingest.py done and committed. Collector running in tmux.
- 2026-11-29: `features.py` written (schema confirmed: X (N,20,5) float32, track_id, end_ts ->
  windows.npz; 180s track split, 15s grid, stride 4, airborne only, numpy only).
  Hans filling 3 TODOs: split_tracks, wrap_angle, make_windows. Verified with reference fills on
  12h of data: 972 tracks -> 18,430 windows in 0.9s.
- 2026-11-29: Hans filled all 3 TODOs, features.py works (19,223 windows). Worst turn window =
  N29MT (a2f446), ~6000 ft, 110 kt, circling a ~3x6 km box over Johor/N. Singapore = REAL orbit
  (survey/patrol), not a glitch. Decision pending: hold out windows with any |turn| > 90 deg from
  training and use them as a free "known weird" test set (23 windows so far).
- 2026-11-29: `train_colab.ipynb` run on Colab T4. Results: threshold=0.6651, test_fpr=1.87%,
  weird_recall=100% (23/23), normal median 0.055 vs weird median 9.49 (172x), max |onnx-torch|
  1.34e-7. Downloaded `trajectory_ae.onnx` + `trajectory_ae.onnx.data` + `model_meta.json`.
- 2026-11-29: `infer.py` completed (all 3 TODOs passed), plus tiny stdlib HTTP server thread
  on `localhost:8000` (`/` -> `hud.html`, `/api/state` -> live traffic + anomalies).
- 2026-11-29: `hud.html` written (MapLibre GL JS + Deck.gl CDN, dark-matter-nolabels, 15%
  opacity normal traffic, neon red actual vs dashed cyan expected, corner telemetry card,
  live mode + `?anomaly_id=N&replay=1` 12s animated zoom-out mode).
- 2026-11-29: Fixed train/serve skew in `infer.py` (now buffers raw pings in `deque(maxlen=120)`,
  reuses `split_tracks()` + `resample()` from `features.py`, 6-min warmup on start, `idx_positions_ts`
  index, and `np.abs(turn).sum()` so figure-8s don't cancel out). Cleared old gap-bug rows from
  `anomalies`.
- 2026-11-29: `clipper.py` written (Playwright headless 1080x1920 + SwiftShader WebGL +
  ffmpeg drawbox/drawtext 2-line hook banner, trims to exact `__REPLAY_STARTED` offset for
  12s H.264 MP4s in `exports/`, clip filter: `holding_loop` or >=2.5x threshold, `MAX_CLIPS=50`
  disk cap, `--once <id>` test mode). All 6 core files now complete!
- 2026-11-29: Tuned `clipper.py` to stay cool overnight: only clips >=330 deg loops or >=4x MSE,
  `MAX_PER_HOUR=3` (picks highest score first, skips excess), `ffmpeg -threads 2`, `30s` cooldown.
  Flushed old backlog. End-to-end 6-file v1 pipeline COMPLETE & VERIFIED!
- NEXT (optional): commit remaining files, add a clean `README.md` for GitHub/interviews, push
  to public GitHub, run all 3 scripts (`ingest.py`, `infer.py`, `clipper.py`) in `tmux` windows
  for 5-7 days, then retrain on full week of data (~250k windows).
