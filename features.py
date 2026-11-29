"""features.py - turn raw aircraft pings into fixed-length windows of motion deltas.

Output windows.npz:
    X        (N, 20, 5) float32   [dlat, dlon, dalt, speed_kt, turn_rate] per 15s step
    track_id (N,)       str       "<icao_hex>_<track_number>"
    end_ts   (N,)       int64     unix time of each window's last step
"""
import sqlite3
from itertools import groupby

import numpy as np

DB_PATH = "radar.db"
OUT_PATH = "windows.npz"
STEP_S = 15        # grid spacing (seconds)
WINDOW = 20        # steps per window -> 5 minutes
STRIDE = 4         # slide 4 steps (1 minute) between windows
MAX_GAP_S = 180    # silence longer than this starts a new track

SQL = """SELECT entity_id, ts, lat, lon, alt_ft, speed_kt, heading_deg
         FROM positions WHERE type = 'aircraft' ORDER BY entity_id, ts"""


def split_tracks(pts: np.ndarray) -> list[np.ndarray]:
    """pts columns: [ts, lat, lon, alt, speed, heading]. Split wherever the time gap > MAX_GAP_S."""
    
    gaps = np.diff(pts[:, 0])
    cut = np.where(gaps > MAX_GAP_S)[0] + 1
    return np.split(pts, cut)

def resample(track: np.ndarray) -> np.ndarray | None:
    """Interpolate one track onto a 15s grid -> (m, 5) [lat, lon, alt, speed, heading], or None."""
    ts = track[:, 0]
    grid = np.arange(ts[0], ts[-1] + 1, STEP_S)
    if len(grid) < WINDOW + 1:                 # need 21 points to get 20 deltas
        return None
    cols = []
    for i in (1, 2, 3, 4):                     # lat, lon, alt, speed
        ok = ~np.isnan(track[:, i])            # skip NULLs (None -> nan)
        if ok.sum() < 2:
            return None
        cols.append(np.interp(grid, ts[ok], track[ok, i]))
    hdg = np.radians(track[:, 5])
    ok = ~np.isnan(hdg)
    if ok.sum() < 2:
        return None
    # interpolate heading via sin/cos so 359 deg -> 1 deg passes through 0, not 180
    s = np.interp(grid, ts[ok], np.sin(hdg[ok]))
    c = np.interp(grid, ts[ok], np.cos(hdg[ok]))
    cols.append(np.degrees(np.arctan2(s, c)) % 360)
    return np.column_stack(cols)


def wrap_angle(d: np.ndarray) -> np.ndarray:
    """Wrap heading differences into [-180, 180). 350 -> 10 is +20, not -340."""
    # TODO(you): 1 line. Hint: shift by +180, take % 360, shift back by -180.
    return (d + 180) % 360 - 180


def to_features(grid: np.ndarray) -> np.ndarray:
    """(m, 5) absolute grid -> (m-1, 5) [dlat, dlon, dalt, speed_kt, turn_rate]. Shared with infer.py."""
    deltas = np.diff(grid[:, :3], axis=0)      # dlat, dlon, dalt
    speed = grid[1:, 3]
    turn = wrap_angle(np.diff(grid[:, 4]))
    return np.column_stack([deltas, speed, turn]).astype(np.float32)


def make_windows(feats: np.ndarray, alt: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Slide a WINDOW-step window by STRIDE over feats. Return (end_index, window) pairs,
    keeping only windows where the plane is airborne (alt > 0) for every step."""
    out = []
  
    for start in range(0, len(feats) - WINDOW + 1, STRIDE):
        end = start + WINDOW
        if (alt[start:end] <= 0).any():
            continue
        out.append((end - 1, feats[start:end]))
        
    return out


def main() -> None:
    # read-only connection: safe to run while ingest.py keeps writing
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    X, ids, ends, n_tracks = [], [], [], 0
    # groupby streams one plane at a time -> memory stays bounded by the biggest plane
    for eid, rows in groupby(conn.execute(SQL), key=lambda r: r[0]):
        pts = np.array([r[1:] for r in rows], dtype=float)
        for k, track in enumerate(split_tracks(pts)):
            grid = resample(track)
            if grid is None:
                continue
            n_tracks += 1
            for end_idx, w in make_windows(to_features(grid), grid[1:, 2]):
                X.append(w)
                ids.append(f"{eid}_{k}")
                ends.append(int(track[0, 0]) + STEP_S * (end_idx + 1))  # feats[i] <-> grid[i+1]
    conn.close()
    if not X:
        raise SystemExit("no windows produced - collect more data")
    X = np.stack(X)
    assert np.isfinite(X).all(), "NaN/inf leaked into windows"
    np.savez_compressed(OUT_PATH, X=X, track_id=np.array(ids), end_ts=np.array(ends, dtype=np.int64))
    print(f"{n_tracks} usable tracks -> {X.shape[0]} windows, X shape {X.shape} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
