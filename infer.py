"""infer.py - live CPU anomaly scoring every 15s using ONNX Runtime + bounded ring buffers."""
import json
import logging
import sqlite3
import time
from collections import deque

import numpy as np
import onnxruntime as ort

from features import STEP_S, WINDOW, to_features

DB_PATH = "radar.db"
MODEL_PATH = "trajectory_ae.onnx"
META_PATH = "model_meta.json"
STALE_S = 180        # drop planes silent longer than 3 min -> bounded memory
COOLDOWN_S = 300     # wait 5 min before flagging the same plane again
TURN_LIMIT = 270.0   # cumulative degrees turned in 5 min -> holding loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("infer")

SCHEMA = """
CREATE TABLE IF NOT EXISTS anomalies (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_ts   INTEGER NOT NULL,
    entity_id     TEXT    NOT NULL,
    callsign      TEXT,
    score         REAL    NOT NULL,
    threshold     REAL    NOT NULL,
    cum_turn_deg  REAL    NOT NULL,
    reason        TEXT    NOT NULL,
    lat           REAL    NOT NULL,
    lon           REAL    NOT NULL,
    alt_ft        REAL,
    speed_kt      REAL,
    actual_path   TEXT    NOT NULL,
    expected_path TEXT    NOT NULL,
    clipped       INTEGER NOT NULL DEFAULT 0
)"""

LATEST_SQL = """
SELECT entity_id, MAX(ts), lat, lon, alt_ft, speed_kt, heading_deg, callsign
FROM positions WHERE type = 'aircraft' AND ts > ? GROUP BY entity_id"""

INSERT_SQL = """
INSERT INTO anomalies (detected_ts, entity_id, callsign, score, threshold, cum_turn_deg,
    reason, lat, lon, alt_ft, speed_kt, actual_path, expected_path)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"""


def evict_stale(buffers: dict, last_seen: dict, now: float) -> None:
    """Delete planes unseen for > STALE_S from BOTH dicts so memory stays bounded."""
    
    stale = [eid for eid, ts in last_seen.items() if now - ts > STALE_S]
    for eid in stale:
        buffers.pop(eid, None)
        last_seen.pop(eid, None)



def rebuild_expected(start_lat: float, start_lon: float, recon: np.ndarray) -> list[list[float]]:
    """Turn model's predicted deltas recon (20, 5) back into 21 [lat, lon] map coordinates."""
    
    lats = start_lat + np.cumsum(recon[:, 0])
    lons = start_lon + np.cumsum(recon[:, 1])
    coords = [[round(float(start_lat), 5), round(float(start_lon), 5)]]
    coords.extend([[round(float(a), 5), round(float(b), 5)] for a, b in zip(lats, lons)])
    return coords



def should_flag(score: float, threshold: float, cum_turn: float,
                last_alert_ts: float | None, now: float) -> str | None:
    """Return 'holding_loop', 'ae_anomaly', or None (normal or inside cooldown)."""
    
    if last_alert_ts is not None and (now - last_alert_ts < COOLDOWN_S):
        return None
    
    if cum_turn > TURN_LIMIT:
        return 'holding loop'

    if score > threshold:
        return 'ae_anomaly'

    return None

def open_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(SCHEMA)
    return conn


def run(conn: sqlite3.Connection, sess: ort.InferenceSession, threshold: float) -> None:
    buffers: dict[str, deque] = {}     # eid -> deque(maxlen=21) of [lat, lon, alt, speed, hdg]
    last_seen: dict[str, float] = {}   # eid -> latest ping ts
    callsigns: dict[str, str | None] = {}
    last_alert: dict[str, float] = {}  # eid -> last anomaly ts (for cooldown)
    since_ts = int(time.time()) - STEP_S

    while True:
        t0 = time.monotonic()
        now = time.time()
        rows = conn.execute(LATEST_SQL, (since_ts,)).fetchall()
        for eid, ts, lat, lon, alt, spd, hdg, cs in rows:
            since_ts = max(since_ts, ts)
            if None in (lat, lon, alt, spd, hdg):
                continue
            if eid not in buffers:
                buffers[eid] = deque(maxlen=WINDOW + 1)
            buffers[eid].append((lat, lon, alt, spd, hdg))
            last_seen[eid] = now
            callsigns[eid] = cs
        evict_stale(buffers, last_seen, now)

        ready_ids, batch, grids = [], [], []
        for eid, buf in buffers.items():
            if len(buf) == WINDOW + 1:
                g = np.array(buf, dtype=np.float64)
                if (g[:, 2] > 0).all():             # airborne only, matches features.py
                    ready_ids.append(eid)
                    grids.append(g)
                    batch.append(to_features(g))

        n_flagged, ms = 0, 0.0
        if batch:
            X = np.stack(batch)                     # (B, 20, 5) float32
            t_inf = time.monotonic()
            recons, scores = sess.run(["recon", "score"], {"x": X})
            ms = (time.monotonic() - t_inf) * 1000
            for eid, g, feats, recon, sc in zip(ready_ids, grids, batch, recons, scores):
                cum_turn = float(abs(feats[:, 4].sum()))
                reason = should_flag(float(sc), threshold, cum_turn, last_alert.get(eid), now)
                if reason:
                    actual = [[round(float(a), 5), round(float(b), 5)] for a, b in g[:, :2]]
                    expected = rebuild_expected(float(g[0, 0]), float(g[0, 1]), recon)
                    conn.execute(INSERT_SQL, (int(now), eid, callsigns.get(eid), float(sc),
                        threshold, cum_turn, reason, float(g[-1, 0]), float(g[-1, 1]),
                        float(g[-1, 2]), float(g[-1, 3]), json.dumps(actual), json.dumps(expected)))
                    last_alert[eid] = now
                    n_flagged += 1
                    log.warning("ANOMALY %s (%s) %s score=%.2f (%.1fx) turn=%.0fdeg",
                                eid, callsigns.get(eid) or "?", reason, sc, sc / threshold, cum_turn)
            if n_flagged:
                conn.commit()
        log.info("tick: %d active, %d ready, %d flagged (%.1fms)", len(buffers), len(batch), n_flagged, ms)
        time.sleep(max(0.0, STEP_S - (time.monotonic() - t0)))


def main() -> None:
    threshold = json.load(open(META_PATH))["threshold"]
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    conn = open_db()
    log.info("loaded %s (threshold=%.4f)", MODEL_PATH, threshold)
    try:
        run(conn, sess, threshold)
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
