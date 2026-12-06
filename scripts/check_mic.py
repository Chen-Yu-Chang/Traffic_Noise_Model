#!/usr/bin/env python3
"""
INMP441 + ESP32 health check (contact / solder / wiring problems), framed firmware
(esp32_mic_framed.ino, protocol "AUD1").

Live:    python3 check_mic.py --port /dev/ttyUSB0 --seconds 60 --save raw_check.bin
Offline: python3 check_mic.py --file raw_check.bin
         (a framed capture, or an old unframed int32 capture)

Stream checks: CRC errors, samples lost on the serial link (frame counter),
samples lost inside the ESP32 (micros clock), ESP32 reboots.

Known signal failure signatures this looks for:
  - SD line not driven (open joint on SD/VDD/GND/SCK/WS, or L/R wrong):
      samples are exactly 0 or -1 in long runs, often switching at 60 Hz
  - mic driven but garbage (bad clock contact / intermittent joint):
      near full-scale values, no sample-to-sample correlation
  - intermittent contact: stuck values, isolated spikes in quiet passages,
      sudden full-scale jumps
"""
import argparse
import binascii
import os
import struct
import sys
import time
from collections import namedtuple

import numpy as np

FS_HZ = 16000
FULL = 2 ** 23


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
# capture / input
# ----------------------------------------------------------------------------
def capture(port, baud, seconds):
    s = open_stream(port, baud, timeout=0.5)
    raw = bytearray()
    t0 = time.time()
    next_print = 0
    while (el := time.time() - t0) < seconds:
        if el >= next_print:
            print(f"  t={int(el):>3}s", flush=True)
            next_print += 10
        raw += s.read(4096)
    s.close()
    return bytes(raw), time.time() - t0


def legacy_samples(raw):
    """Old unframed int32 stream: find the byte alignment, return (samples, invalid mask)."""
    a = np.frombuffer(raw, np.uint8)

    def groups(o):
        return a[o:o + (len(a) - o) // 4 * 4].reshape(-1, 4)

    def bad(g):
        return g[:, 3] != np.where(g[:, 2] & 0x80, 255, 0)

    off = min(range(4), key=lambda o: bad(groups(o)).mean())
    g = groups(off)
    return g.copy().view("<i4").reshape(-1), bad(g)


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def highpass(x, fc=50.0):
    try:
        from scipy import signal
        b, a = signal.butter(4, fc, "hp", fs=FS_HZ)
        return signal.filtfilt(b, a, x)
    except ImportError:            # fallback: remove 20 ms moving average
        k = int(FS_HZ / fc)
        return x - np.convolve(x, np.ones(k) / k, mode="same")


def db(v):
    return 20 * np.log10(max(float(v), 1e-12) / FULL)


def analyse(samples, skip_s=1.0, rate=None, stream=None, invalid=None):
    skip = int(skip_s * FS_HZ)
    x = np.asarray(samples).astype(np.int64)[skip:]
    n = len(x)
    xf = x.astype(float)
    invalid = np.zeros(n, bool) if invalid is None else np.asarray(invalid)[skip:skip + n]
    results = []        # (name, status, detail)

    def add(name, ok, detail, warn=False):
        results.append((name, "PASS" if ok else ("WARN" if warn else "FAIL"), detail))

    # 1. stream integrity
    if stream is not None:
        add("Frames received", stream.frames > 0,
            f"{stream.frames} frames, {stream.skipped} bytes outside frames")
        add("CRC errors", stream.crc_errors == 0, f"{stream.crc_errors} corrupted frames discarded")
        add("Samples lost on serial link", stream.lost == 0, f"{stream.lost} samples (filled with zeros)")
        add("Samples lost inside ESP32 (est.)", stream.esp_lost == 0, f"~{stream.esp_lost} samples", warn=True)
        add("ESP32 reboots", stream.reboots == 0, f"{stream.reboots}")
    else:
        add("Byte alignment / sign extension (old stream)", invalid.mean() < 1e-4,
            f"{int(invalid.sum())} invalid samples ({invalid.mean():.4%})")
    if rate:
        add("Sample rate", 15800 < rate < 16200, f"{rate:.0f} Hz (expected ~16000)")

    # 2. SD not driven (open-line signature)
    z01 = np.isin(x, (0, -1))
    add("Mic is driving the SD line", z01.mean() < 0.01,
        f"samples exactly 0/-1: {z01.mean():.2%} (>1% = floating line / no contact)")

    # 3. garbage signature
    lag1 = []
    for i in range(0, n - FS_HZ + 1, FS_HZ):
        s = xf[i:i + FS_HZ]
        if s.std() > 0:
            lag1.append(np.corrcoef(s[:-1], s[1:])[0, 1])
    med_lag1 = float(np.median(lag1)) if lag1 else 0.0
    add("Signal continuity", med_lag1 > 0.8,
        f"median lag-1 correlation {med_lag1:.2f} (real sound >0.8; garbage <0.3)")

    # 4. short garbage bursts: uncorrelated AND evenly spread (crest ~1.7-3).
    #    A clap is also weakly correlated inside 50 ms, but it has a high crest factor (>6).
    hop = 800
    nfr = n // hop
    fr_lag1 = np.ones(nfr)
    fr_crest = np.full(nfr, 99.0)
    for k in range(nfr):
        s = xf[k * hop:(k + 1) * hop]
        if s.std() > 0:
            fr_lag1[k] = np.corrcoef(s[:-1], s[1:])[0, 1]
            fr_crest[k] = np.max(np.abs(s - s.mean())) / s.std()
    garbage = (fr_lag1 < 0.5) & (fr_crest < 4.5)
    add("Garbage bursts (50 ms corr<0.5, not impulsive)", garbage.sum() == 0,
        f"{int(garbage.sum())} frames"
        + (f", from t={[float(round(k * hop / FS_HZ + skip_s, 2)) for k in np.flatnonzero(garbage)[:6]]}"
           if garbage.any() else ""))

    # 5. stuck values
    ch = np.flatnonzero(np.diff(x) != 0) + 1
    runs = np.diff(np.r_[0, ch, n])
    starts = np.r_[0, ch]
    stuck = [(float(starts[i] / FS_HZ + skip_s), int(runs[i]), int(x[starts[i]]))
             for i in np.flatnonzero(runs >= 8)]
    add("Stuck values (>=8 identical samples)", len(stuck) == 0,
        f"{len(stuck)} found"
        + (f", e.g. t={stuck[0][0]:.3f}s value={stuck[0][2]} for {stuck[0][1]} samples" if stuck else ""))

    # 6. glitches in quiet passages
    y = highpass(xf)
    frame_rms = np.array([np.sqrt(np.mean(y[i * hop:(i + 1) * hop] ** 2)) for i in range(nfr)])
    floor = np.median(frame_rms) if nfr else 0.0
    loud = frame_rms >= floor * 3               # more than ~10 dB above the floor
    # quiet = this frame and two neighbours on each side are quiet (clap tails are not glitches)
    quiet = ~(np.convolve(loud.astype(int), np.ones(5, int), mode="same") > 0)
    dx = np.diff(xf)
    w = 320                                     # local scale over +-20 ms
    loc = np.array([np.median(np.abs(dx[max(0, i - w):i + w])) for i in range(0, len(dx), w)])
    T = 30 * (np.repeat(loc, w)[:len(dx)] * 1.4826 + 1)
    up, dn, Ti = dx[:-1], -dx[1:], T[:-1]       # x[i]-x[i-1], x[i]-x[i+1]
    spikes = np.flatnonzero((np.abs(up) > Ti) & (np.abs(dn) > Ti) & (np.sign(up) == np.sign(dn))
                            & (np.abs(xf[2:] - xf[:-2]) < Ti / 3)) + 1
    jumps = np.flatnonzero(np.abs(dx) > 0.25 * FULL)
    ev = np.unique(np.r_[spikes, jumps])
    quiet_ev = [i for i in ev if i // hop < nfr and quiet[i // hop]]
    add("Glitches in quiet passages (bad contact)", len(quiet_ev) == 0,
        f"{len(quiet_ev)} found"
        + (f", at {[float(round(i / FS_HZ + skip_s, 3)) for i in quiet_ev[:8]]}" if quiet_ev
           else " (jumps during real sounds are normal)"))

    # 7. sample drops at firmware buffer boundaries (256 samples)
    dd = np.abs(np.diff(xf, 2))
    ph = np.array([np.median(dd[p::256]) for p in range(256)])
    ratio = ph.max() / (np.median(ph) + 1e-9)
    add("Dropped samples (firmware buffer edges)", ratio < 1.5, f"edge/average {ratio:.2f} (~1 is normal)", warn=True)

    # 8. mains hum (bad ground)
    try:
        from scipy import signal
        f, P = signal.welch(xf - xf.mean(), FS_HZ, nperseg=16000)
        Pd = 10 * np.log10(P + 1e-30)
        i60 = np.argmin(abs(f - 60))
        hum = Pd[i60] - np.median(Pd[(f > 45) & (f < 75)])
        add("60 Hz mains hum (ground/supply)", hum < 10, f"60 Hz is {hum:+.1f} dB above its neighbourhood", warn=True)
    except ImportError:
        pass

    # report
    print(f"\nAnalysed {n} samples ({n / FS_HZ:.1f} s, first {skip_s:.1f} s skipped)\n")
    wid = max(len(r[0]) for r in results)
    for name, st, detail in results:
        print(f"[{st}] {name.ljust(wid)}  {detail}")

    print("\nPer second (after 50 Hz high-pass):")
    print("   s |  RMS dBFS | peak dBFS |  0/-1 % |  invalid | garbage | quiet glitches")
    qev = np.array(quiet_ev, dtype=int)
    for s in range(n // FS_HZ):
        a_, b_ = s * FS_HZ, (s + 1) * FS_HZ
        seg = y[a_:b_]
        print(f"{s + skip_s:4.0f} | {db(np.sqrt(np.mean(seg ** 2))):9.1f} | {db(np.max(np.abs(seg))):9.1f} | "
              f"{z01[a_:b_].mean():8.2%} | {int(invalid[a_:b_].sum()):8d} | "
              f"{int(garbage[s * 20:(s + 1) * 20].sum()):7d} | {int(((qev >= a_) & (qev < b_)).sum()):6d}")

    fails = [r for r in results if r[1] == "FAIL"]
    print("\nResult:", "ALL PASS" if not fails else "PROBLEMS -> " + ", ".join(r[0] for r in fails))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description="INMP441 + ESP32 health check (framed AUD1 stream)")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--file", help="analyse an existing raw .bin instead of capturing")
    ap.add_argument("--save", help="also save the raw capture to this file")
    ap.add_argument("--skip", type=float, default=1.0, help="seconds to ignore at the start")
    args = ap.parse_args()

    if args.file:
        raw, elapsed = open(args.file, "rb").read(), None
    else:
        print(f"Capturing {args.seconds:.0f} s ...")
        raw, elapsed = capture(args.port, args.baud, args.seconds)
        if args.save:
            open(args.save, "wb").write(raw)
            print("raw saved ->", args.save)

    framed = raw.count(MAGIC) >= max(1, len(raw) // 2000)
    if framed:
        p = FrameParser()
        frames = []
        for i in range(0, len(raw), 4096):
            frames += p.feed(raw[i:i + 4096])
        x = join_frames(frames, stop_at_reboot=True)
        invalid, stream = None, p
        for line in p.text[:3]:
            print(f"ESP32 text: {line!r}")
    elif args.file:
        print("No AUD1 frames in the file: analysing it as an old unframed int32 stream.")
        x, invalid = legacy_samples(raw)
        stream = None
    else:
        print("No AUD1 frames received. Is the ESP32 running esp32_mic_framed.ino?")
        return 1

    rate = len(x) / elapsed if elapsed else None
    if len(x) < FS_HZ * (args.skip + 2):
        print(f"Too little data: {len(x)} samples. Is the ESP32 sending?")
        return 1
    return analyse(x, args.skip, rate, stream, invalid)


if __name__ == "__main__":
    sys.exit(main())
