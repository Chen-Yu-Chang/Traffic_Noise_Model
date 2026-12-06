#!/usr/bin/env python3
"""
Jetson receiver for the ESP32 + INMP441 mono stream, framed firmware
(esp32_mic_framed.ino, protocol "AUD1").

Each frame carries a sample counter, the ESP32 micros() clock and a CRC-16, so the
receiver knows exactly where samples were lost. Samples lost on the serial link are
written as silence, so a sample's position in the WAV stays on the real timeline;
every gap is logged.

Outputs (unless --no-save):
  audio_YYYYmmdd_HHMMSS.wav   24-bit mono WAV, rotated every --rotate-min minutes
  audio_YYYYmmdd_HHMMSS.csv   one row per frame: position in this WAV, ESP32 sample
                              counter, ESP32 micros, host monotonic / unix arrival time
  events.log                  open / gap / reboot / CRC / warning events

Usage:
  python3 receive_audio.py                         # /dev/ttyUSB0, save to ./recordings
  python3 receive_audio.py --port /dev/ttyUSB0 --out ./recordings --rotate-min 10
  python3 receive_audio.py --no-save               # monitor levels only
  python3 receive_audio.py --duration 3600         # stop after 1 hour (for drop tests)
"""
import argparse
import binascii
import csv
import os
import struct
import sys
import time
import wave
from collections import namedtuple
from datetime import datetime

import numpy as np

FULL_SCALE = 2 ** 23          # 24-bit full scale
MAX_FILL_S = 10.0             # longer gaps start a new file instead of writing silence


# ----------------------------------------------------------------------------
# Framed ESP32 stream (protocol "AUD1", firmware esp32_mic_framed.ino)
#   'AUD1' | first_sample u32 | t_us u32 | n_samples u16 | flags u16 |
#   n x int32 (sign-extended 24-bit PCM) | crc16 (CCITT-FALSE) over everything before it
# ----------------------------------------------------------------------------
MAGIC = b"AUD1"
HEADER = struct.Struct("<4sIIHH")
FLAG_BOOT = 0x0002
MAX_FRAME_SAMPLES = 4096

Frame = namedtuple("Frame", "first t_us flags samples gap reboot")
# gap    = samples missing just before this frame (serial-link loss, by the counter)
# reboot = True if the ESP32 restarted before this frame (counter reset)


class FrameParser:
    """Feed raw serial bytes; get back CRC-checked frames."""

    def __init__(self):
        self.buf = bytearray()
        self.frames = 0
        self.crc_errors = 0
        self.skipped = 0              # bytes outside valid frames (boot log, noise)
        self.lost = 0                 # samples lost on the serial link (counter gaps)
        self.esp_lost = 0             # estimate: samples lost inside the ESP32 (micros clock)
        self.reboots = 0
        self.text = []                # printable lines between frames, e.g. "ERR I2S begin failed"
        self._next = None
        self._t_last = None

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                self._drop(len(self.buf) - 3)        # keep a possibly split magic word
                return out
            self._drop(i)
            if len(self.buf) < HEADER.size:
                return out
            _, first, t_us, n, flags = HEADER.unpack_from(self.buf, 0)
            if n == 0 or n > MAX_FRAME_SAMPLES:
                self._drop(1)
                continue
            end = HEADER.size + 4 * n
            if len(self.buf) < end + 2:
                return out
            body = bytes(self.buf[:end])
            if binascii.crc_hqx(body, 0xFFFF) != struct.unpack_from("<H", self.buf, end)[0]:
                self.crc_errors += 1
                self._drop(1)
                continue
            del self.buf[:end + 2]
            samples = np.frombuffer(body, dtype="<i4", offset=HEADER.size).copy()

            gap, reboot = 0, False
            if self._next is not None:
                d = (first - self._next) % 2 ** 32
                if flags & FLAG_BOOT or d >= 2 ** 31:
                    reboot = True
                    self.reboots += 1
                else:
                    gap = d
                    self.lost += d
            self._next = (first + n) % 2 ** 32
            self.frames += 1
            self._esp_clock_check(t_us, n, gap, reboot)
            out.append(Frame(first, t_us, flags, samples, gap, reboot))

    def _esp_clock_check(self, t_us, n, gap, reboot):
        # micros() advances by n/16000 s per frame. Samples lost before the ESP32 reads
        # them (I2S DMA overflow) make the clock run ahead of the sample count for good.
        # The minimum over 0.5 s windows ignores loop iterations that were merely late.
        if reboot or self._t_last is None:
            self._t_last, self._el_us, self._cnt, self._win, self._prev_min = t_us, 0, 0, [], None
            return
        self._el_us += (t_us - self._t_last) % 2 ** 32
        self._t_last = t_us
        self._cnt += gap + n
        self._win.append(self._el_us * 16e-3 - self._cnt)    # micros -> samples at 16 kHz
        if len(self._win) >= 32:
            m = min(self._win)
            self._win = []
            if self._prev_min is not None and m - self._prev_min > 64:
                self.esp_lost += int(round(m - self._prev_min))
            self._prev_min = m

    def _drop(self, n):
        if n <= 0:
            return
        chunk = bytes(self.buf[:n])
        del self.buf[:n]
        self.skipped += n
        for line in chunk.decode("ascii", "ignore").replace("\r", "\n").split("\n"):
            line = "".join(c for c in line if c.isprintable()).strip()
            words = [w for w in line.split() if sum(c.isalpha() for c in w) >= 2]
            if len(line) >= 8 and len(words) >= 2 and len(self.text) < 10:
                self.text.append(line)


def port_users(port):
    """Other processes that have this serial port open."""
    try:
        target = os.path.realpath(port)
    except OSError:
        return []
    users = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.path.realpath(f"/proc/{pid}/fd/{fd}") == target:
                    cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
                    users.append((int(pid), cmd.decode(errors="replace").strip()))
                    break
        except OSError:
            continue
    return users


def open_stream(port, baud, timeout=0.2, tries=3):
    """Open the port without resetting the ESP32 and check that AUD1 frames arrive.
    A bad first open (seen as ~19 kB/s of garbage) is fixed by reopening."""
    import serial
    users = port_users(port)
    if users:
        lines = "\n".join(f"  PID {p}: {c}" for p, c in users)
        raise SystemExit(f"Serial port {port} is already open in another process:\n{lines}\n"
                         f"Stop it (kill <PID>) or wait for it to finish.")
    why = ""
    for attempt in range(1, tries + 1):
        s = serial.Serial()
        s.exclusive = True
        s.port, s.baudrate, s.timeout = port, baud, timeout
        s.dtr, s.rts = True, False            # never RTS-on/DTR-off (= ESP32 reset)
        s.open()
        s.dtr = False
        time.sleep(0.3)
        s.reset_input_buffer()
        p = FrameParser()
        t0 = time.time()
        while time.time() - t0 < 0.6:
            p.feed(s.read(4096))
        if p.frames >= 20 and p.crc_errors <= 1:
            if attempt > 1:
                print(f"(stream OK on open #{attempt}; before: {why})")
            return s
        if p.frames == 0:
            why = (f"no AUD1 frames, ESP32 printed {p.text[0]!r}" if p.text
                   else "no AUD1 frames (old firmware, wrong port or baud?)")
        else:
            why = f"only {p.frames} good frames and {p.crc_errors} CRC errors in 0.6 s"
        print(f"!! Bad serial stream: {why}. Closing and reopening ({attempt}/{tries})")
        s.close()
        time.sleep(0.5)
    raise SystemExit(f"Serial stream bad on {tries} consecutive opens ({why}). "
                     f"Replug the ESP32 and retry.")


def join_frames(frames, stop_at_reboot=False):
    """Frames -> one int32 array on the ESP32 timeline (serial gaps filled with zeros)."""
    parts = []
    for f in frames:
        if f.reboot and stop_at_reboot:
            break
        if 0 < f.gap <= 10 * 60 * 16000:
            parts.append(np.zeros(f.gap, np.int32))
        parts.append(f.samples.astype(np.int32))
    return np.concatenate(parts) if parts else np.zeros(0, np.int32)


# ----------------------------------------------------------------------------
# Recorder: rotating WAV + per-frame CSV
# ----------------------------------------------------------------------------
def dbfs(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12) / FULL_SCALE)


class Recorder:
    def __init__(self, outdir: str, rate: int, rotate_s: float):
        self.outdir, self.rate, self.rotate_s = outdir, rate, rotate_s
        os.makedirs(outdir, exist_ok=True)
        self.wav = None
        self._open()

    def _open(self):
        stem = datetime.now().strftime("audio_%Y%m%d_%H%M%S")
        self.path = os.path.join(self.outdir, stem + ".wav")
        self.wav = wave.open(self.path, "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(3)               # 24-bit
        self.wav.setframerate(self.rate)
        self.csvf = open(os.path.join(self.outdir, stem + ".csv"), "w", newline="")
        self.csvw = csv.writer(self.csvf)
        self.csvw.writerow(["file_sample_start", "n_samples", "esp_first_sample", "esp_t_us",
                            "t_monotonic", "t_unix", "note"])
        self.n_file = 0
        self.t_open = time.monotonic()
        print(f"[rec] writing {self.path}")

    def write(self, samples: np.ndarray, esp_first: int, esp_t_us: int, t_mono: float, t_unix: float):
        self.csvw.writerow([self.n_file, len(samples), esp_first, esp_t_us,
                            f"{t_mono:.6f}", f"{t_unix:.6f}", ""])
        # int32 little-endian -> keep the low 3 bytes = 24-bit PCM
        raw = samples.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        self.wav.writeframes(raw)              # writeframes keeps the header valid after each call
        self.n_file += len(samples)

    def fill(self, n: int, esp_first: int, t_mono: float, t_unix: float):
        """Silence for samples lost on the serial link, so later samples keep their time."""
        self.csvw.writerow([self.n_file, n, esp_first, "", f"{t_mono:.6f}", f"{t_unix:.6f}", "GAP_FILL"])
        self.wav.writeframes(bytes(3 * n))
        self.n_file += n

    def maybe_rotate(self):
        if time.monotonic() - self.t_open >= self.rotate_s:
            self.new_file()

    def new_file(self):
        self.close()
        self._open()

    def flush(self):
        if self.wav:
            self.csvf.flush()

    def close(self):
        if self.wav:
            self.wav.close()
            self.csvf.close()
            self.wav = None


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ESP32 INMP441 framed serial receiver")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--rate", type=int, default=16000, help="nominal sample rate")
    ap.add_argument("--out", default="./recordings")
    ap.add_argument("--rotate-min", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=0, help="seconds, 0 = until Ctrl+C")
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds of data to discard after opening")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "events.log"), "a")

    def event(msg):
        line = f"{datetime.now().isoformat(timespec='milliseconds')}  {msg}"
        print(line)
        logf.write(line + "\n")
        logf.flush()

    ser = open_stream(args.port, args.baud, timeout=0.5)
    event(f"opened {args.port} @ {args.baud}, AUD1 frames OK")
    parser = FrameParser()
    rec = None if args.no_save else Recorder(args.out, args.rate, args.rotate_min * 60)

    t_start = time.monotonic()
    t_first = None                # monotonic time of the first kept frame
    timeline = 0                  # samples on the ESP32 timeline since then (incl. gaps)
    received = 0                  # samples actually received
    crc_seen = esp_lost_seen = 0
    text_seen = 0
    sec_n, sec_sq, sec_peak, t_last_print = 0, 0.0, 0, time.monotonic()

    try:
        while True:
            now = time.monotonic()
            if args.duration and now - t_start >= args.duration:
                break

            chunk = ser.read(4096)
            t_mono, t_unix = time.monotonic(), time.time()
            if not chunk:
                event("WARNING no data for 0.5 s")
                continue

            frames = parser.feed(chunk)
            if parser.crc_errors > crc_seen:
                event(f"CRC ERROR: {parser.crc_errors - crc_seen} corrupted frame(s) discarded")
                crc_seen = parser.crc_errors
            if parser.esp_lost > esp_lost_seen:
                event(f"ESP32-SIDE LOSS: ~{parser.esp_lost - esp_lost_seen} samples lost before "
                      f"the ESP32 read them (I2S overflow?)")
                esp_lost_seen = parser.esp_lost
            while text_seen < len(parser.text):
                event(f"ESP32 text: {parser.text[text_seen]!r}")
                text_seen += 1

            for f in frames:
                n = len(f.samples)
                if now - t_start < args.warmup:          # drop the first moments after opening
                    continue
                if t_first is not None:
                    if f.reboot:
                        event(f"REBOOT: ESP32 restarted (counter now {f.first}); starting a new file")
                        if rec:
                            rec.new_file()
                    elif f.gap:
                        event(f"GAP: {f.gap} samples ({f.gap / args.rate * 1000:.1f} ms) lost on the "
                              f"serial link before ESP32 sample {f.first}")
                        if rec:
                            if f.gap <= MAX_FILL_S * args.rate:
                                rec.fill(f.gap, (f.first - f.gap) % 2 ** 32, t_mono, t_unix)
                            else:
                                rec.new_file()
                        timeline += f.gap
                else:
                    t_first = t_mono

                if rec:
                    rec.write(f.samples, f.first, f.t_us, t_mono, t_unix)
                    rec.maybe_rotate()
                timeline += n
                received += n

                s = f.samples.astype(np.float64)
                sec_n += n
                sec_sq += float(np.sum(s * s))
                sec_peak = max(sec_peak, int(np.max(np.abs(f.samples))))

            if t_first is not None and t_mono - t_last_print >= 1.0:
                rms = (sec_sq / max(sec_n, 1)) ** 0.5
                eff_rate = timeline / max(t_mono - t_first, 1e-6)
                print(f"rate {eff_rate:8.1f} Hz | RMS {dbfs(rms):6.1f} dBFS | peak {dbfs(sec_peak):6.1f} dBFS | "
                      f"lost {parser.lost} | esp lost ~{parser.esp_lost} | crc {parser.crc_errors} | "
                      f"reboots {parser.reboots}")
                sec_n, sec_sq, sec_peak, t_last_print = 0, 0.0, 0, t_mono
                if rec:
                    rec.flush()

    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        if rec:
            rec.close()
        elapsed = (time.monotonic() - t_first) if t_first else 0
        summary = (f"STOP: {received} samples received in {elapsed:.1f} s "
                   f"(ESP32 timeline {timeline} samples, effective {timeline / elapsed if elapsed else 0:.1f} Hz), "
                   f"lost on serial link {parser.lost}, lost inside ESP32 ~{parser.esp_lost}, "
                   f"CRC errors {parser.crc_errors}, reboots {parser.reboots}, skipped bytes {parser.skipped}")
        event(summary)
        logf.close()


if __name__ == "__main__":
    sys.exit(main())
