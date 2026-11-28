"""ingest.py - poll adsb.fi (aircraft) + stream aisstream.io (vessels) into SQLite."""
import asyncio
import json
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

ADSB_URL = "https://opendata.adsb.fi/api/v3/lat/3.11/lon/101.63/dist/250"
POLL_SECONDS = 5          # adsb.fi allows 1 req/s; 5s is polite and plenty
AIS_URL = "wss://stream.aisstream.io/v0/stream"
AIS_BOX = [[[1.0, 99.0], [6.5, 104.5]]]   # Strait of Malacca: [[lat_min, lon_min], [lat_max, lon_max]]
FLUSH_ROWS, FLUSH_SECONDS = 200, 5         # batch vessel inserts: whichever comes first
DB_PATH = "radar.db"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingest")
logging.getLogger("httpx").setLevel(logging.WARNING)

SCHEMA = """
CREATE TABLE IF NOT EXISTS positions (
    ts          INTEGER NOT NULL,   -- unix seconds when the position was observed
    entity_id   TEXT    NOT NULL,   -- ICAO hex (aircraft) or MMSI (vessel)
    type        TEXT    NOT NULL,   -- 'aircraft' | 'vessel'
    lat         REAL    NOT NULL,
    lon         REAL    NOT NULL,
    alt_ft      REAL,               -- NULL if unknown, 0 if on ground
    speed_kt    REAL,
    heading_deg REAL,
    callsign    TEXT,
    PRIMARY KEY (entity_id, ts)     -- same entity + same second = duplicate -> ignored
)"""
INSERT_SQL = "INSERT OR IGNORE INTO positions VALUES (?,?,?,?,?,?,?,?,?)"


def open_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")  # lets other scripts read while we write
    conn.execute(SCHEMA)
    return conn


def save(conn: sqlite3.Connection, rows: list[tuple]) -> int:
    """Insert rows, return how many were actually new."""
    before = conn.total_changes
    conn.executemany(INSERT_SQL, rows)
    conn.commit()
    return conn.total_changes - before


# ---------------------------------------------------------------- aircraft

def parse_altitude(alt) -> float | None:
    """adsb.fi sends alt_baro as a number, the string 'ground', or omits it."""
    if alt == "ground":
        return 0.0
    elif isinstance(alt, (int, float)) and not isinstance(alt, bool):
        return float(alt)
    return None


def parse_aircraft(ac: dict, now_s: float) -> tuple | None:
    """Turn one adsb.fi aircraft dict into a row tuple, or None if it has no position."""
    if "lat" not in ac or "lon" not in ac:
        return None
    ts = round(now_s - ac.get("seen_pos", 0))   # true observation time
    callsign = (ac.get("flight") or "").strip() or None
    return (ts, ac["hex"], "aircraft", ac["lat"], ac["lon"],
            parse_altitude(ac.get("alt_baro")), ac.get("gs"), ac.get("track"), callsign)


async def poll_aircraft(conn: sqlite3.Connection) -> None:
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            started = time.monotonic()
            try:
                resp = await client.get(ADSB_URL)
                resp.raise_for_status()                 # 429/500 -> HTTPStatusError
                data = resp.json()
                now_s = data["now"] / 1000              # API gives milliseconds
                rows = [r for ac in data.get("ac", []) if (r := parse_aircraft(ac, now_s))]
                log.info("aircraft: %d with position, %d new rows", len(rows), save(conn, rows))
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("aircraft poll failed: %r", e)  # log and keep going, never crash
            await asyncio.sleep(max(0.0, POLL_SECONDS - (time.monotonic() - started)))


# ---------------------------------------------------------------- vessels

def ais_value(v, unavailable: float) -> float | None:
    """AIS uses magic numbers for 'not available' (lat 91, lon 181, Sog 102.3, Cog 360)."""
    # TODO(you): 2-3 lines.
    #   None                         -> None
    #   abs(v) >= unavailable        -> None   (the magic number, or anything beyond it)
    #   otherwise                    -> float(v)
    if v == None or abs(v) >= unavailable:
        return None
    else:
        return float(v)


def parse_ais_time(s: str | None) -> int:
    """'2026-11-28 14:20:01.123456789 +0000 UTC' -> unix seconds. Falls back to now."""
    try:
        dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (TypeError, ValueError):
        return int(time.time())


def parse_vessel(msg: dict) -> tuple | None:
    """Turn one aisstream PositionReport message into a row tuple, or None."""
    if msg.get("MessageType") != "PositionReport":
        return None
    meta = msg.get("MetaData", {})
    pr = msg.get("Message", {}).get("PositionReport", {})
    lat, lon = ais_value(pr.get("Latitude"), 91), ais_value(pr.get("Longitude"), 181)
    if lat is None or lon is None or "MMSI" not in meta:
        return None
    
    ts          = parse_ais_time(meta.get("time_utc"))
    entity_id   = str(meta["MMSI"])
    alt_ft      = None
    speed_kt    = ais_value(pr.get("Sog"), 102.3)
    heading_deg = ais_value(pr.get("Cog"), 360)
    callsign    = (meta.get("ShipName") or "").strip() or None
    return (ts, entity_id, "vessel", lat, lon,
            alt_ft, speed_kt, heading_deg, callsign)


def next_backoff(delay: float, cap: float = 60.0) -> float:
    """Exponential backoff: 1 -> 2 -> 4 -> ... -> cap."""
    # TODO(you): 1 line. Double the delay but never exceed cap. Hint: min()
    return min(delay*2, cap)


async def stream_vessels(conn: sqlite3.Connection, api_key: str) -> None:
    sub = json.dumps({"APIKey": api_key, "BoundingBoxes": AIS_BOX,
                      "FilterMessageTypes": ["PositionReport"]})
    delay, buf, last_flush = 1.0, [], time.monotonic()
    while True:
        try:
            async with connect(AIS_URL, compression="deflate", open_timeout=30) as ws:
                await ws.send(sub)                      # must arrive within 3s of opening
                log.info("vessels: connected, subscribed")
                async for raw in ws:
                    try:
                        msg = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        log.warning("vessels: skipped malformed frame")
                        continue
                    if "error" in msg:                  # e.g. bad API key; server closes after
                        raise RuntimeError(msg["error"])
                    if row := parse_vessel(msg):
                        buf.append(row)
                        delay = 1.0                     # reset only after REAL data arrives
                    if len(buf) >= FLUSH_ROWS or time.monotonic() - last_flush >= FLUSH_SECONDS:
                        log.info("vessels: %d new rows", save(conn, buf))
                        buf, last_flush = [], time.monotonic()
        except (OSError, TimeoutError, WebSocketException, RuntimeError) as e:
            log.warning("vessels: stream dropped (%r), retrying in %.0fs", e, delay)
        await asyncio.sleep(delay)
        delay = next_backoff(delay)


# ---------------------------------------------------------------- main

async def run(conn: sqlite3.Connection) -> None:
    tasks = [poll_aircraft(conn)]
    if key := os.environ.get("AISSTREAM_KEY"):
        tasks.append(stream_vessels(conn, key))
    else:
        log.warning("AISSTREAM_KEY not set - running aircraft only")
    await asyncio.gather(*tasks)


def main() -> None:
    conn = open_db()
    try:
        asyncio.run(run(conn))
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
