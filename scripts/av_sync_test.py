#!/usr/bin/env python3
"""
Audio/video sync test: record the D455 colour stream and the ESP32 + INMP441 audio
(framed firmware esp32_mic_framed.ino, protocol "AUD1") at the same time, then build
one video with the audio track plus a scrolling audio strip under the picture. Watch it
and check that each clap is heard (and its spike crosses the red centre line) in the
same frame where the hands meet.

Record (on the Jetson, from ~/noise_monitor):
    python scripts/av_sync_test.py --seconds 30

Re-render an existing test with the audio shifted (positive = audio plays later):
    python scripts/av_sync_test.py --render data/av_test/<folder> --audio-offset-ms -60
    (folders recorded with the old unframed firmware can still be re-rendered)

Output folder data/av_test/<YYYYmmdd_HHMMSS>/
    av_sync.mp4       video + audio + audio strip   <- watch this
    audio.wav         audio aligned to the first video frame
    claps.csv         sound onsets found in the audio: time from video start + frame number
    video_raw.avi, frames.csv, audio_raw.bin, audio_chunks.csv, meta.json  (for --render)

How the two streams are put on one clock (both use the Jetson clock):
  - video: each frame's timestamp from D455Camera (same clock main.py uses)
  - audio: every serial read is stamped with time.time(). Each frame carries the ESP32
    sample counter, so the position of every sample is exact even if frames were lost.
    A line fit of "sample counter" vs "arrival time" gives the real sample rate, and its
    lower envelope removes read jitter. What is left is the fixed pipeline delay
    (I2S DMA + ESP32 loop + USB serial), which is what this test makes visible.
"""
import argparse
import binascii
import csv
import json
import os
import shutil
import struct
import subprocess
import sys
import multiprocessing as mp
import time
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import numpy as np

FS_NOM = 16000
STRIP_H = 120          # height of the audio strip under the picture (px)
STRIP_SPAN = 1.0       # seconds of audio shown across the strip (centre = now)

CUES = [(2, "CLAP (keep both hands in the picture)"), (4, "CLAP"), (6, "CLAP"), (8, "CLAP"), (10, "CLAP"),
        (13, 'SPEAK: say "pa, ba, pa" clearly'), (16, 'SPEAK: count "one, two, three, four"'),
        (20, "CLAP"), (22, "CLAP"), (24, "CLAP"), (27, "Stay quiet until the end")]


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
            plain = sum(c.isalnum() or c in " .,:;()_-=/" for c in line)
            if len(line) >= 8 and len(words) >= 2 and plain >= 0.95 * len(line) and len(self.text) < 10:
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
# capture
# ----------------------------------------------------------------------------
def audio_process(port, baud, out_dir, stop_evt, ready_evt, err_q):
    """Runs in its own process (no GIL shared with the camera loop): reads the serial
    port as fast as possible and writes the raw bytes + read times straight to disk.
    Run as a thread, it was starved while the camera loop held the GIL, the kernel
    serial buffer overflowed and frames were lost."""
    try:
        s = open_stream(port, baud)
        ready_evt.set()
        out_dir = Path(out_dir)
        with open(out_dir / "audio_raw.bin", "wb") as fb, \
                open(out_dir / "audio_chunks.csv", "w", newline="") as fc:
            w_ = csv.writer(fc)
            w_.writerow(["t_unix_after_read", "n_bytes"])
            while not stop_evt.is_set():
                d = s.read(2048)             # 2048 B ~ 32 ms of audio -> fine time stamps
                t = time.time()
                if d:
                    fb.write(d)
                    w_.writerow([f"{t:.6f}", len(d)])
        s.close()
    except BaseException as exc:             # SystemExit from open_stream included
        err_q.put(f"{type(exc).__name__}: {exc}")
        ready_evt.set()


def record(args):
    out = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    # start the audio reader process before the camera libraries are loaded
    stop_evt, ready_evt, err_q = mp.Event(), mp.Event(), mp.Queue()
    audio = mp.Process(target=audio_process, args=(args.port, args.baud, str(out), stop_evt, ready_evt, err_q),
                       daemon=True)
    audio.start()
    ready_evt.wait(15)
    time.sleep(0.2)                          # let an error message reach the queue
    if not err_q.empty() or not audio.is_alive():
        audio.join(2)
        msg = err_q.get(timeout=1) if not err_q.empty() else "audio process exited"
        raise SystemExit(f"Could not open the serial port: {msg}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    from noise_monitor.camera import D455Camera

    cam = D455Camera(args.width, args.height, args.fps)
    cam.start()
    writer = None
    frames = []
    try:
        t_settle = time.time()
        while time.time() - t_settle < 3.0:  # camera auto-exposure settles
            cam.read()
        print(f"\nRecording {args.seconds:.0f} s. Stand 1-2 m in front of the camera; "
              f"keep the mic next to the camera.\n")
        t0 = time.time()
        cue_i = 0
        while (el := time.time() - t0) < args.seconds:
            while cue_i < len(CUES) and el >= CUES[cue_i][0]:
                if CUES[cue_i][0] < args.seconds:
                    print(f">>> t={CUES[cue_i][0]:>2}s  {CUES[cue_i][1]}", flush=True)
                cue_i += 1
            f = cam.read()
            img = f.color
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(out / "video_raw.avi"),
                                         cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (w, h))
            writer.write(img)
            frames.append((f.index, f.ts))
    finally:
        cam.stop()
        if writer is not None:
            writer.release()
        time.sleep(0.3)                      # audio keeps running a bit past the last frame
        stop_evt.set()
        audio.join(5)
        if audio.is_alive():
            audio.terminate()

    time.sleep(0.2)
    if not err_q.empty():
        raise SystemExit(f"Audio capture failed: {err_q.get(timeout=1)}")
    n_audio = (out / "audio_raw.bin").stat().st_size
    with open(out / "frames.csv", "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["frame_index", "ts_unix"])
        for i, ts in frames:
            w_.writerow([i, f"{ts:.6f}"])
    (out / "meta.json").write_text(json.dumps(
        {"fps": args.fps, "seconds": args.seconds, "port": args.port, "protocol": "AUD1"}, indent=2))
    print(f"\nDone: {len(frames)} frames, {n_audio} audio bytes -> {out}")
    return out


# ----------------------------------------------------------------------------
# audio timeline
# ----------------------------------------------------------------------------
def _fit(n_end, t):
    """Line fit of arrival time vs samples complete; lower envelope removes read jitter."""
    keep = t > t[0] + 0.5                              # skip the first half second
    if keep.sum() < 10:
        keep = np.ones(len(t), bool)
    slope, _ = np.polyfit(n_end[keep], t[keep], 1)     # seconds per sample
    resid = t[keep] - n_end[keep] * slope
    t_first = float(resid.min())
    jitter = resid - t_first
    info = {"fs_effective": round(float(1 / slope), 1),
            "read_jitter_ms_median": round(float(np.median(jitter)) * 1000, 1),
            "read_jitter_ms_p95": round(float(np.percentile(jitter, 95)) * 1000, 1)}
    return slope, t_first, info


def audio_timeline(raw, chunk_t, chunk_n):
    """Return (samples float64, time of sample 0, seconds per sample, info)."""
    if raw.count(MAGIC) >= max(1, len(raw) // 2000):
        return _timeline_framed(raw, chunk_t, chunk_n)
    return _timeline_legacy(raw, chunk_t, chunk_n)


def _timeline_framed(raw, chunk_t, chunk_n):
    p = FrameParser()
    frames, arrival = [], []
    pos, stopped = 0, False
    for t, n in zip(chunk_t, chunk_n):
        for f in p.feed(raw[pos:pos + n]):
            if f.reboot:
                stopped = True
                break
            frames.append(f)
            arrival.append(t)                          # the frame's last byte had arrived by t
        if stopped:
            break
        pos += n
    if not frames:
        raise SystemExit("No AUD1 frames in audio_raw.bin (old firmware?)")
    if stopped:
        print("!! ESP32 rebooted during the recording; only the part before the reboot is used")
    base = frames[0].first
    n_end = np.array([(f.first - base) % 2 ** 32 + len(f.samples) for f in frames], float)
    slope, t_first, info = _fit(n_end, np.array(arrival))
    x = join_frames(frames).astype(np.float64)        # serial gaps filled with zeros
    info.update({"protocol": "AUD1", "frames": p.frames, "crc_errors": p.crc_errors,
                 "lost_samples": p.lost, "esp_lost_est": p.esp_lost, "reboots": p.reboots})
    return x, t_first, slope, info


def _timeline_legacy(raw, chunk_t, chunk_n):
    """Old unframed firmware: guess byte alignment, count samples from the byte count."""
    a = np.frombuffer(raw, np.uint8)

    def signext_ok(o):
        g = a[o:o + (min(len(a), 64000) - o) // 4 * 4].reshape(-1, 4)
        return (g[:, 3] == np.where(g[:, 2] & 0x80, 255, 0)).mean()

    off = max(range(4), key=signext_ok)
    x = a[off:off + (len(a) - off) // 4 * 4].copy().view("<i4").astype(np.float64)
    n_end = ((np.cumsum(chunk_n) - off) // 4).astype(float)
    slope, t_first, info = _fit(n_end, np.asarray(chunk_t, float))
    info.update({"protocol": "legacy", "byte_offset": off, "signext_ok": round(float(signext_ok(off)), 4)})
    return x, t_first, slope, info


# ----------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------
def remove_dc(x, k=400):
    """Cheap high-pass (~40 Hz): subtract a k-sample moving average."""
    c = np.cumsum(np.r_[0.0, x])
    h = k // 2
    idx = np.arange(len(x))
    lo, hi = np.clip(idx - h, 0, len(x)), np.clip(idx + h, 0, len(x))
    return x - (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def find_onsets(y, fs, start_s=0.3):
    """Sharp sound onsets (claps, plosives): 5 ms energy rising >15 dB above the floor."""
    hop = int(0.005 * fs)
    n = len(y) // hop
    if n < 2:
        return []
    e = 10 * np.log10(np.mean(y[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    floor = np.median(e)
    onsets, last = [], -1e9
    for i in range(1, n):
        t = i * hop / fs
        if t < start_s:
            continue
        if e[i] > floor + 15 and e[i] - e[i - 1] > 6 and t - last > 0.25:
            # refine to the first sample above half of the local peak
            seg = np.abs(y[i * hop - hop: i * hop + 4 * hop])
            j = int(np.argmax(seg >= 0.5 * seg.max()))
            onsets.append((i * hop - hop + j) / fs)
            last = t
    return onsets


def render(folder, offset_ms):
    import cv2
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    fps = float(meta["fps"])
    with open(folder / "frames.csv") as fh:
        ts = np.array([float(r["ts_unix"]) for r in csv.DictReader(fh)])
    with open(folder / "audio_chunks.csv") as fh:
        rows = list(csv.DictReader(fh))
    chunk_t = [float(r["t_unix_after_read"]) for r in rows]
    chunk_n = [int(r["n_bytes"]) for r in rows]
    x, ta0, spp, info = audio_timeline((folder / "audio_raw.bin").read_bytes(), chunk_t, chunk_n)

    T0, T1 = ts[0], ts[-1] + 1 / fps
    gaps = np.diff(ts)
    print(f"Video: {len(ts)} frames, actual {len(ts) / (ts[-1] - ts[0]):.2f} fps, "
          f"max frame gap {gaps.max() * 1000:.0f} ms, gaps >1.5 frames: {int((gaps > 1.5 / fps).sum())}")
    print(f"Audio: {info}")
    if (not 15800 < info["fs_effective"] < 16200 or info.get("signext_ok", 1.0) < 0.99
            or info.get("crc_errors", 0) or info.get("lost_samples", 0) or info.get("reboots", 0)):
        print("!! Audio stream had problems (see the line above). Lost samples are filled with "
              "silence, so the timing stays right, but check the ESP32 with check_mic.py.")

    # audio on the video clock: output sample m plays at T0 + m/FS_NOM
    y = remove_dc(x)
    m = np.arange(int((T1 - T0) * FS_NOM))
    src = (T0 + m / FS_NOM - offset_ms / 1000.0 - ta0) / spp   # fractional source index
    ya = np.interp(src, np.arange(len(y)), y, left=0.0, right=0.0)
    ref = np.percentile(np.abs(ya[ya != 0]), 99.5) if np.any(ya) else 1.0
    z = 0.95 * np.tanh(ya / ref * 0.3 / 0.95)                     # loud enough, claps soft-limited
    _write_wav(folder / "audio.wav", z)

    onsets = find_onsets(ya, FS_NOM)
    with open(folder / "claps.csv", "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["t_from_video_start_s", "nearest_frame"])
        for t in onsets:
            w_.writerow([f"{t:.3f}", int(round(t * fps))])

    # 1 ms envelope for the strip
    blk = FS_NOM // 1000
    nb = len(z) // blk
    env = np.abs(z[:nb * blk]).reshape(nb, blk).max(axis=1)
    env = env / max(env.max(), 1e-9)

    cap = cv2.VideoCapture(str(folder / "video_raw.avi"))
    ok, img = cap.read()
    if not ok:
        raise SystemExit("Cannot read video_raw.avi")
    H, W = img.shape[:2]
    outH = H + STRIP_H
    final = folder / "av_sync.mp4"
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [ff, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{outH}", "-r", f"{fps}", "-i", "-",
               "-i", str(folder / "audio.wav"),
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "128k", "-shortest", str(final)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        sink = proc.stdin.write
    else:
        print("!! ffmpeg not found: writing a silent av_sync_silent.mp4 + audio.wav. "
              "Install it (sudo apt install ffmpeg) and re-run with --render to get the version with sound.")
        vw = cv2.VideoWriter(str(folder / "av_sync_silent.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, outH))
        sink = lambda b: vw.write(np.frombuffer(b, np.uint8).reshape(outH, W, 3))  # noqa: E731

    onset_frames = {int(round(t * fps)) for t in onsets}
    rows_idx = np.arange(STRIP_H)[:, None]
    mid = STRIP_H // 2
    src_i = 0                                    # index of frame currently in `img`
    n_out = int(round((T1 - T0) * fps))
    for k in range(n_out):
        tk = T0 + k / fps
        while src_i + 1 < len(ts) and ts[src_i + 1] <= tk + 1e-4:
            ok, nxt = cap.read()
            if not ok:
                break
            img, src_i = nxt, src_i + 1
        frame = np.zeros((outH, W, 3), np.uint8)
        frame[:H] = img
        # strip: columns cover [now - span/2, now + span/2]
        cols_ms = ((tk - T0) * 1000 + (np.arange(W) / W - 0.5) * STRIP_SPAN * 1000).astype(int)
        valid = (cols_ms >= 0) & (cols_ms < nb)
        amp = np.where(valid, env[np.clip(cols_ms, 0, nb - 1)], 0.0)
        bar = np.abs(rows_idx - mid) <= (amp[None, :] * (mid - 4))
        strip = np.full((STRIP_H, W, 3), 25, np.uint8)
        strip[bar] = (80, 220, 80)
        strip[:, W // 2 - 1:W // 2 + 1] = (0, 0, 255)
        for t in onsets:                                     # yellow ticks at detected onsets
            c = int(((t - (tk - T0)) / STRIP_SPAN + 0.5) * W)
            if 0 <= c < W:
                strip[:10, max(c - 1, 0):c + 2] = (0, 255, 255)
        frame[H:] = strip
        if k in onset_frames:                                # red border on the onset frame
            cv2.rectangle(frame, (2, 2), (W - 3, H - 3), (0, 0, 255), 4)
        cv2.putText(frame, f"t={tk - T0:6.3f}s  frame {k}  audio offset {offset_ms:+.0f} ms",
                    (8, H + STRIP_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        sink(frame.tobytes())
    cap.release()
    if ff:
        proc.stdin.close()
        proc.wait()
        if proc.returncode != 0:
            raise SystemExit("ffmpeg failed (libx264 missing?). Try: sudo apt install ffmpeg")
    else:
        vw.release()

    print(f"\nSound onsets found (s from video start): {[round(t, 3) for t in onsets]}")
    print(f"Finished -> {final if ff else folder / 'av_sync_silent.mp4'}")
    return final


def _write_wav(path, z):
    import wave
    w = wave.open(str(path), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(FS_NOM)
    w.writeframes((np.clip(z, -1, 1) * 32767).astype("<i2").tobytes())
    w.close()


def main():
    ap = argparse.ArgumentParser(description="D455 + INMP441 audio/video sync test (framed AUD1 stream)")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="data/av_test")
    ap.add_argument("--render", help="re-render an existing test folder instead of recording")
    ap.add_argument("--audio-offset-ms", type=float, default=0.0,
                    help="shift audio when rendering (positive = audio plays later)")
    args = ap.parse_args()
    folder = Path(args.render) if args.render else record(args)
    render(folder, args.audio_offset_ms)


if __name__ == "__main__":
    main()
