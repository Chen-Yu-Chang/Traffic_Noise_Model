"""Check the ESP32 microphone link on its own (no camera, no database).

    ./nm test-audio                 # 15 s live dB meter
    ./nm test-audio --wav test.wav  # also save the audio to listen to

Prints twice per second: loudness, measured sample rate, lost samples, CRC errors.
Clap or talk near the mic: the dB number should jump.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.aud1 import AUD1Error, open_stream  # noqa: E402
from noise_monitor.audio import AudioPipeline, find_serial_port, write_wav  # noqa: E402
from noise_monitor.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--seconds", type=float, default=15)
ap.add_argument("--wav", default=None, help="save the received audio to this .wav file")
args = ap.parse_args()

a = load_config(args.config).get("audio", {})
port = a.get("port", "auto")
port = find_serial_port() if port == "auto" else port
if port is None:
    raise SystemExit("No ESP32 found (/dev/ttyUSB*, /dev/ttyACM*). Check the cable.")
print("Serial port:", port)

logs = []
pipe = AudioPipeline(lambda kind, p: logs.append(p) if kind == "log" else None,
                     sample_rate=a.get("sample_rate", 16000),
                     calibration_offset_db=a.get("calibration_offset_db", 123.01),
                     clips_enabled=False, ring_seconds=max(30, args.seconds + 5))
try:
    ser = open_stream(port, int(a.get("baud", 921600)))
except AUD1Error as exc:
    raise SystemExit(f"Can't read the ESP32: {exc}")

t0 = last = time.time()
try:
    while time.time() - t0 < args.seconds:
        data = ser.read(2048)
        pipe.feed(data, time.time())
        while logs:
            print("  !", logs.pop(0)[1])
        if time.time() - last >= 0.5:
            last = time.time()
            s = pipe.status()
            lvl = s["last_laeq"] or 0.0
            bar = "#" * int(max(0, min(50, lvl - 30)))
            rate = s["fs_effective"] or 0
            print(f"{lvl:5.1f} dBA |{bar:<50}| {rate:7.0f} Hz | lost {s['lost']} | "
                  f"crc {s['crc_errors']} | reboots {s['reboots']}")
finally:
    ser.close()

s = pipe.status()
print(f"\n{s['frames']} frames, {s['lost']} samples lost on USB, ~{s['esp_lost']} lost in the ESP32, "
      f"{s['crc_errors']} CRC errors, measured {s['fs_effective']} Hz")
if args.wav:
    audio = pipe.ring.read(max(pipe.stream_start, pipe.ring.end - pipe.ring.n), pipe.ring.end)
    if audio is not None:
        write_wav(Path(args.wav), audio, pipe.fs)
        print(f"Saved {len(audio) / pipe.fs:.1f} s to {args.wav}")
