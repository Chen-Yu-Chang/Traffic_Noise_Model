"""The ESP32 "AUD1" serial protocol (firmware esp32/esp32_mic_framed).

Parser and port-opening logic come from the teammate's receive_audio.py /
av_sync_test.py (same behaviour), collected here so the main program and the
tools share one copy. Differences: errors raise AUD1Error instead of exiting
the program, and an encoder is included for tests / simulation.

Frame (little-endian):
  'AUD1' | first_sample u32 | t_us u32 | n_samples u16 | flags u16 |
  n x int32 (sign-extended 24-bit PCM) | crc16 (CCITT-FALSE, init 0xFFFF) over everything before it
"""

from __future__ import annotations

import binascii
import os
import struct
import time
from collections import namedtuple

import numpy as np

MAGIC = b"AUD1"
HEADER = struct.Struct("<4sIIHH")
FLAG_SHORT = 0x0001
FLAG_BOOT = 0x0002
MAX_FRAME_SAMPLES = 4096
FULL_SCALE = float(2 ** 23)           # 24-bit PCM
NOMINAL_FS = 16000

Frame = namedtuple("Frame", "first t_us flags samples gap reboot")
# gap    = samples missing just before this frame (serial-link loss, by the counter)
# reboot = True if the ESP32 restarted before this frame (counter reset)


class AUD1Error(RuntimeError):
    pass


def encode_frame(first: int, samples: np.ndarray, t_us: int = 0, flags: int = 0) -> bytes:
    """Build a frame exactly like the ESP32 firmware (for tests and simulation).
    `samples` are int-valued 24-bit PCM (or floats in -1..1, which are scaled)."""
    s = np.asarray(samples)
    if s.dtype.kind == "f":
        s = np.clip(np.round(s * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1)
    body = HEADER.pack(MAGIC, first & 0xFFFFFFFF, t_us & 0xFFFFFFFF, len(s), flags) \
        + s.astype("<i4").tobytes()
    return body + struct.pack("<H", binascii.crc_hqx(body, 0xFFFF))


class FrameParser:
    """Feed raw serial bytes; get back CRC-checked frames."""

    def __init__(self, nominal_fs: int = NOMINAL_FS):
        self.fs = nominal_fs
        self.buf = bytearray()
        self.frames = 0
        self.crc_errors = 0
        self.skipped = 0              # bytes outside valid frames (boot log, noise)
        self.lost = 0                 # samples lost on the serial link (counter gaps)
        self.esp_lost = 0             # estimate: samples lost inside the ESP32 (micros clock)
        self.reboots = 0
        self.text: list[str] = []     # printable lines between frames, e.g. "ERR I2S begin failed"
        self._next = None
        self._t_last = None

    def feed(self, data: bytes) -> list[Frame]:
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
        # micros() advances by n/fs s per frame. Samples lost before the ESP32 reads
        # them (I2S DMA overflow) make the clock run ahead of the sample count for good.
        # The minimum over 0.5 s windows ignores loop iterations that were merely late.
        if reboot or self._t_last is None:
            self._t_last, self._el_us, self._cnt, self._win, self._prev_min = t_us, 0, 0, [], None
            return
        self._el_us += (t_us - self._t_last) % 2 ** 32
        self._t_last = t_us
        self._cnt += gap + n
        self._win.append(self._el_us * self.fs / 1e6 - self._cnt)    # micros -> samples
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
            plain = sum(c.isalnum() or c in " .,:;()_-=/" for c in line)
            if len(line) >= 8 and len(words) >= 2 and plain >= 0.95 * len(line) and len(self.text) < 10:
                self.text.append(line)


def port_users(port: str) -> list[tuple[int, str]]:
    """Other processes that have this serial port open (e.g. receive_audio.py)."""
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


def open_stream(port: str, baud: int = 921600, timeout: float = 0.2, tries: int = 3,
                exclusive: bool = True):
    """Open the port without resetting the ESP32 and check that AUD1 frames arrive.
    A bad first open (seen as ~19 kB/s of garbage) is fixed by reopening."""
    import serial
    users = port_users(port)
    if users:
        lines = "; ".join(f"PID {p}: {c}" for p, c in users)
        raise AUD1Error(f"serial port {port} is already open in another process ({lines}). "
                        f"Stop it first (e.g. receive_audio.py / av_sync_test.py).")
    why = ""
    for attempt in range(1, tries + 1):
        s = serial.Serial()
        if exclusive:
            s.exclusive = True
        s.port, s.baudrate, s.timeout = port, baud, timeout
        s.dtr, s.rts = True, False            # never RTS-on/DTR-off (= ESP32 reset)
        s.open()
        try:
            s.dtr = False
        except OSError:                       # ports without modem lines (e.g. test ptys)
            pass
        time.sleep(0.3)
        s.reset_input_buffer()
        p = FrameParser()
        t0 = time.time()
        while time.time() - t0 < 0.6:
            p.feed(s.read(4096))
        if p.frames >= 20 and p.crc_errors <= 1:
            return s
        if p.frames == 0:
            why = (f"no AUD1 frames, ESP32 printed {p.text[0]!r}" if p.text
                   else "no AUD1 frames (old firmware, wrong port or baud?)")
        else:
            why = f"only {p.frames} good frames and {p.crc_errors} CRC errors in 0.6 s"
        s.close()
        time.sleep(0.5)
    raise AUD1Error(f"serial stream bad on {tries} consecutive opens ({why}). Replug the ESP32.")
