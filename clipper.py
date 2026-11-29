"""clipper.py - watch radar.db anomalies, capture 12s 9:16 vertical MP4 clips via Playwright + ffmpeg."""
import logging
import math
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright

DB_PATH = "radar.db"
HUD_URL = "http://127.0.0.1:8000"
EXPORT_DIR = Path("exports")
FONT_PATH = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
POLL_SECONDS = 15
MIN_SCORE_MULT = 4.0    # only auto-clip dramatic events: >=330 deg loop OR score >= 4x threshold
MIN_LOOP_DEG = 330.0
MAX_PER_HOUR = 3        # rate limit: keeps laptop cool & yields ~1-3 top clips/day
COOL_SECONDS = 30       # let CPU cool between clips
MAX_CLIPS = 50          # disk cap: keep newest 50 MP4s (~150 MB max)

LANDMARKS = [
    ("KLIA", 2.7456, 101.7099),
    ("SUBANG", 3.1306, 101.5493),
    ("PORT KLANG", 3.0000, 101.3900),
    ("JOHOR / SINGAPORE", 1.3521, 103.8198),
    ("PENANG", 5.2971, 100.2769),
    ("MELAKA", 2.2634, 102.2516),
    ("IPOH", 4.5679, 101.0921),
    ("MALACCA STRAIT", 2.5000, 101.0000),
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("clipper")


def nearest_place(lat: float, lon: float) -> str:
    """Return nearest Malaysian/Singapore landmark name for the top hook banner."""
    best_name, best_km = "PENINSULAR MALAYSIA", 9999.0
    for name, la, lo in LANDMARKS:
        km = math.hypot(lat - la, lon - lo) * 111.0
        if km < best_km:
            best_name, best_km = name, km
    return f"NEAR {best_name}" if best_km < 90 else "OVER MALACCA STRAIT"


def is_clip_worthy(row: sqlite3.Row) -> bool:
    """Filter out minor turns/blips so exports/ only holds scroll-stopping events."""
    return row["cum_turn_deg"] >= MIN_LOOP_DEG or (row["score"] / row["threshold"]) >= MIN_SCORE_MULT


def escape_drawtext(s: str) -> str:
    """Escape characters that ffmpeg drawtext treats as syntax."""
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def enforce_disk_cap() -> None:
    """Keep at most MAX_CLIPS newest MP4s in exports/ so disk never fills."""
    clips = sorted(EXPORT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    for old in clips[:-MAX_CLIPS] if len(clips) > MAX_CLIPS else []:
        old.unlink(missing_ok=True)
        log.info("pruned old clip %s (cap=%d)", old.name, MAX_CLIPS)


def record_clip(row: sqlite3.Row) -> Path:
    """Record 12s 1080x1920 HUD replay and burn a 2-line hook banner with ffmpeg."""
    EXPORT_DIR.mkdir(exist_ok=True)
    aid = row["id"]
    cs = (row["callsign"] or row["entity_id"]).upper()
    place = nearest_place(row["lat"], row["lon"])
    mult = row["score"] / row["threshold"]
    alt = f"{int(row['alt_ft']):,} FT" if row["alt_ft"] else "ALT N/A"

    if row["reason"] == "holding_loop":
        line1 = f"ANOMALY DETECTED  |  {int(row['cum_turn_deg'])} DEG HOLDING LOOP"
    else:
        line1 = f"AI ANOMALY  |  {mult:.1f}X RECONSTRUCTION ERROR"
    line2 = f"{cs}  |  {place}  |  {alt}"

    stamp = datetime.fromtimestamp(row["detected_ts"]).strftime("%Y%m%d_%H%M%S")
    out_mp4 = EXPORT_DIR / f"{stamp}_{cs}_id{aid}.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=[
                "--use-gl=angle", "--use-angle=swiftshader",
                "--enable-webgl", "--ignore-gpu-blocklist",
            ])
            ctx = browser.new_context(
                viewport={"width": 1080, "height": 1920},
                record_video_dir=tmp,
                record_video_size={"width": 1080, "height": 1920},
            )
            t_open = time.monotonic()
            page = ctx.new_page()
            page.goto(f"{HUD_URL}/?anomaly_id={aid}&replay=1", wait_until="domcontentloaded", timeout=20000)
            page.wait_for_function("window.__REPLAY_STARTED === true", timeout=15000)
            start_offset = max(0.0, time.monotonic() - t_open)
            page.wait_for_function("window.__REPLAY_DONE === true", timeout=25000)
            webm = Path(page.video.path())
            ctx.close()         # flushes webm to disk
            browser.close()

        vf = ",".join([
            "drawbox=x=0:y=90:w=iw:h=168:color=0x070b12@0.82:t=fill",
            "drawbox=x=0:y=90:w=iw:h=5:color=0xff3b30@0.95:t=fill",
            f"drawtext=fontfile={FONT_PATH}:text='{escape_drawtext(line1)}'"
            ":fontcolor=0xff5e3a:fontsize=34:x=(w-text_w)/2:y=124",
            f"drawtext=fontfile={FONT_PATH}:text='{escape_drawtext(line2)}'"
            ":fontcolor=white:fontsize=30:x=(w-text_w)/2:y=182",
        ])
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-threads", "2",
            "-ss", f"{start_offset:.2f}", "-i", str(webm), "-t", "12",
            "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    enforce_disk_cap()
    mb = out_mp4.stat().st_size / 1e6
    log.info("saved %s (%.1f MB)", out_mp4, mb)
    return out_mp4


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")

    # Single-clip test mode: python3 clipper.py --once <anomaly_id>
    if len(sys.argv) == 3 and sys.argv[1] == "--once":
        row = conn.execute("SELECT * FROM anomalies WHERE id=?", (int(sys.argv[2]),)).fetchone()
        if not row:
            raise SystemExit(f"anomaly id {sys.argv[2]} not found")
        record_clip(row)
        return

    log.info("watching %s (max %d/hr, cap=%d clips)...", DB_PATH, MAX_PER_HOUR, MAX_CLIPS)
    clip_times: list[float] = []
    try:
        while True:
            rows = conn.execute("SELECT * FROM anomalies WHERE clipped = 0 ORDER BY score DESC").fetchall()
            for row in rows:
                now = time.time()
                clip_times = [t for t in clip_times if now - t < 3600]
                if not is_clip_worthy(row) or len(clip_times) >= MAX_PER_HOUR:
                    conn.execute("UPDATE anomalies SET clipped = -1 WHERE id=?", (row["id"],))
                    conn.commit()
                    continue
                try:
                    record_clip(row)
                    conn.execute("UPDATE anomalies SET clipped = 1 WHERE id=?", (row["id"],))
                    conn.commit()
                    clip_times.append(time.time())
                    time.sleep(COOL_SECONDS)        # let laptop cool between clips
                except Exception as e:
                    log.warning("clip failed for #%d (is infer.py running on :8000?): %r", row["id"], e)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
