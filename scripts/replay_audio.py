"""Replay a recorded AUD1 stream through the real audio pipeline (no ESP32 needed).

Works on the folders av_sync_test.py makes (data/av_test/<time>/ with audio_raw.bin +
audio_chunks.csv). Prints the measured sample rate, packet health and the loudest
moments, and writes levels.csv (one dB(A) value per 125 ms) into the folder.

    python scripts/replay_audio.py data/av_test/20261123_184556
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.audio import AudioPipeline  # noqa: E402
from noise_monitor.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
folder = Path(args.folder)

a = load_config(args.config).get("audio", {})
levels, logs = [], []
pipe = AudioPipeline(lambda kind, p: (levels if kind == "level" else logs).append(p),
                     sample_rate=a.get("sample_rate", 16000),
                     calibration_offset_db=a.get("calibration_offset_db", 123.01),
                     sync_offset_ms=a.get("sync_offset_ms", 0.0), clips_enabled=False)

raw = (folder / "audio_raw.bin").read_bytes()
with open(folder / "audio_chunks.csv") as fh:
    rows = list(csv.DictReader(fh))
pos = 0
for r in rows:
    n = int(r["n_bytes"])
    pipe.feed(raw[pos:pos + n], float(r["t_unix_after_read"]))
    pos += n

st = pipe.status()
print(json.dumps(st, indent=2))
for lvl, msg in logs:
    print("  log:", msg)

with open(folder / "levels.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["ts_unix", "laeq_db", "lzeq_db"])
    w.writerows(levels)

frames_csv = folder / "frames.csv"
t_video0 = None
if frames_csv.exists():
    with open(frames_csv) as fh:
        t_video0 = float(next(csv.DictReader(fh))["ts_unix"])
loud = sorted(levels, key=lambda r: -r[1])[:10]
print("\nLoudest 125 ms blocks (time from video start if available):")
for ts, la, lz in sorted(loud):
    rel = f"{ts - t_video0:7.3f} s" if t_video0 else f"{ts:.3f}"
    print(f"  {rel}   {la:5.1f} dB(A)")
print(f"\nwrote {folder / 'levels.csv'} ({len(levels)} rows)")
