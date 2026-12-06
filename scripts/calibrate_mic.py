"""Calibrate the ESP32 microphone against a reference sound level meter.

1. Put the ESP32 mic right next to the reference meter (set to dBA, "Fast").
2. Play a steady sound (pink noise or recorded traffic) from a speaker.
3. Run:  ./nm calibrate --seconds 20
4. While it measures, watch the meter and estimate its average reading.
5. Type that reading when asked; the new calibration_offset_db can be saved for you.

Repeat at 2-3 volumes (e.g. ~60, ~70, ~80 dBA). The offsets should agree within ~1 dB.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.aud1 import AUD1Error, open_stream  # noqa: E402
from noise_monitor.audio import AudioPipeline, find_serial_port  # noqa: E402
from noise_monitor.config import load_config, set_value  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--seconds", type=float, default=20)
args = ap.parse_args()

a = load_config(args.config).get("audio", {})
offset = float(a.get("calibration_offset_db", 123.01))
port = a.get("port", "auto")
port = find_serial_port() if port == "auto" else port
if port is None:
    raise SystemExit("No ESP32 found.")
values = []
pipe = AudioPipeline(lambda kind, p: values.append(p[1]) if kind == "level" else None,
                     sample_rate=a.get("sample_rate", 16000), calibration_offset_db=offset,
                     clips_enabled=False)
try:
    ser = open_stream(port, int(a.get("baud", 921600)))
except AUD1Error as exc:
    raise SystemExit(f"Can't read the ESP32: {exc}")

t0 = time.time()
while time.time() - t0 < 1.5:                 # warm-up (filters settle)
    pipe.feed(ser.read(2048), time.time())
values.clear()
print(f"Measuring for {args.seconds:.0f} s. Keep the sound steady...")
t0 = time.time()
while time.time() - t0 < args.seconds:
    pipe.feed(ser.read(2048), time.time())
ser.close()
if not values:
    raise SystemExit("No audio received.")

leq = 10 * math.log10(sum(10 ** (v / 10) for v in values) / len(values))
print(f"\nESP32 measured: {leq:.1f} dBA (average of {len(values)} readings), "
      f"current offset {offset:.2f}")
ref = float(input("Reference meter reading in dBA: "))
new_offset = offset + (ref - leq)
print(f"\nDifference: {ref - leq:+.1f} dB")
print(f"New calibration_offset_db: {new_offset:.2f}")
if input("Save it to config.yaml now? [Y/n] ").strip().lower() in ("", "y", "yes"):
    set_value(args.config, "audio.calibration_offset_db", round(new_offset, 2))
    print("Saved.")
