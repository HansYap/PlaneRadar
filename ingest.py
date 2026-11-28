"""ingest.py - poll adsb.fi for aircraft near Petaling Jaya and store positions in SQLite."""
import asyncio
import logging
import sqlite3
import time

import httpx

ADSB_URL = "https://opendata.adsb.fi/api/v3/lat/3.11/lon/101.63/dist/250"
POLL_SECONDS = 5          # adsb.fi allows 1 req/s; 5s is polite and plenty
DB_PATH = "radar.db"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingest")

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
    PRIMARY KEY (entity_id, ts)     -- same plane + same second = duplicate -> ignored
)"""


def open_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")  # lets other scripts read while we write
    conn.execute(SCHEMA)
    return conn


def parse_altitude(alt) -> float | None:
    """adsb.fi sends alt_baro as a number, the string 'ground', or omits it."""
    # TODO(you): 3-5 lines.
    #   'ground'        -> 0.0
    #   a number        -> that number as float
    #   anything else   -> None   (missing, garbage)
    # Hint: isinstance(alt, (int, float))

    if alt == 'ground':
        return 0.0
    elif isinstance(alt, (int, float)) and not isinstance(alt, bool):
        return float(alt)
    else:
        return None


def parse_aircraft(ac: dict, now_s: float) -> tuple | None:
    """Turn one adsb.fi aircraft dict into a row tuple, or None if it has no position."""
    if "lat" not in ac or "lon" not in ac:
        return None
    
    ts        = round(now_s - ac.get("seen_pos", 0))   # true observation time
    entity_id = ac["hex"]
    kind = "aircraft"
    lat = ac.get("lat")
    lon = ac.get("lon")
    alt_ft    = parse_altitude(ac.get("alt_baro"))
    speed_kt  = ac.get("gs")   
    heading_deg = ac.get("track")
    callsign  = (ac.get("flight") or "").strip() or None   # "MAS123  " -> "MAS123", "" -> None
    
    return (ts, entity_id, kind, lat, lon, alt_ft, speed_kt, heading_deg, callsign)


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
                before = conn.total_changes
                conn.executemany("INSERT OR IGNORE INTO positions VALUES (?,?,?,?,?,?,?,?,?)", rows)
                conn.commit()
                log.info("aircraft: %d with position, %d new rows", len(rows), conn.total_changes - before)
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("aircraft poll failed: %r", e)  # log and keep going, never crash
            # sleep the remainder so each cycle is ~POLL_SECONDS regardless of request time
            await asyncio.sleep(max(0.0, POLL_SECONDS - (time.monotonic() - started)))


def main() -> None:
    conn = open_db()
    try:
        asyncio.run(poll_aircraft(conn))
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
