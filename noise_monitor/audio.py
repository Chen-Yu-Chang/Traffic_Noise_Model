"""Audio side on the Jetson: ESP32 microphone (AUD1 frames over USB) -> dB levels, WAV, clips.

What happens to the sound, step by step:

1. FrameParser   (aud1.py) reads the ESP32's AUD1 frames, checks the CRC, and
                 uses the frame counter to see exactly which samples were lost.
2. SampleClock   puts every sample on the Jetson clock (the camera's clock):
                 a line fit of "sample counter" vs. "arrival time" gives the REAL
                 sample rate (the ESP32 runs at ~16 030-16 080 Hz, not exactly 16 000),
                 and the lower edge of the points removes USB read jitter.
                 audio.sync_offset_ms then corrects the fixed pipeline delay
                 measured with scripts/av_sync_test.py.
3. LevelMeter    every 125 ms: loudness in dB(A) and unweighted dB  -> audio_levels table.
4. WavRecorder   (collect mode) continuous 24-bit .wav + a .csv with one row per frame.
5. Clips         for every vehicle: a clip around t_pass -> data/clips/*.wav + audio_clips row;
                 "background" clips now and then when no vehicle is around.

All of this runs in its OWN PROCESS (AudioService). The teammate found that as a
thread it was starved by the camera loop (Python's GIL), the serial buffer
overflowed and frames were lost. The process talks to the main program through
two queues: requests in (clips, stop), results out (levels, clips, status).
"""

from __future__ import annotations

import csv
import glob
import logging
import math
import multiprocessing as mp
import queue
import threading
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .aud1 import FULL_SCALE, NOMINAL_FS, AUD1Error, FrameParser, open_stream
from .events import iso_utc

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- clock
class SampleClock:
    """Sample index (ESP32 timeline) <-> Jetson time.

    Every frame gives a point (index after its last sample, time it was read).
    A straight-line fit over the last `window_s` seconds gives seconds-per-sample
    (the real sample rate); the line is then moved down to the LOWEST point, i.e.
    the frame that waited least in buffers, which removes the read jitter.
    """

    def __init__(self, nominal_fs: int = NOMINAL_FS, window_s: float = 120.0,
                 refit_every_s: float = 1.0, offset_ms: float = 0.0, min_fit_s: float = 3.0):
        self.nominal_fs = nominal_fs
        self.window_s = window_s
        self.refit_every_s = refit_every_s
        self.offset_s = offset_ms / 1000.0
        self.min_fit_s = min_fit_s
        self.n: deque = deque()
        self.t: deque = deque()
        self.spp = 1.0 / nominal_fs          # seconds per sample
        self.t0: Optional[float] = None      # time of index 0 (before offset_s)
        self._last_fit = -1e18

    def reset(self) -> None:
        self.n.clear()
        self.t.clear()
        self.spp = 1.0 / self.nominal_fs
        self.t0 = None
        self._last_fit = -1e18

    @property
    def ready(self) -> bool:
        return self.t0 is not None

    @property
    def fs_effective(self) -> float:
        return 1.0 / self.spp

    def update(self, arrival: float, end_index: int) -> None:
        self.n.append(float(end_index))
        self.t.append(arrival)
        while self.t and arrival - self.t[0] > self.window_s:
            self.n.popleft()
            self.t.popleft()
        if arrival - self._last_fit >= self.refit_every_s:
            self._refit()
            self._last_fit = arrival
        else:                                  # cheap update between refits
            cand = arrival - end_index * self.spp
            self.t0 = cand if self.t0 is None else min(self.t0, cand)

    def _refit(self) -> None:
        n = np.fromiter(self.n, float)
        t = np.fromiter(self.t, float)
        if len(n) >= 20 and t[-1] - t[0] >= self.min_fit_s:
            slope = np.polyfit(n - n[0], t - t[0], 1)[0]
            if 0.97 / self.nominal_fs < slope < 1.03 / self.nominal_fs:   # sanity: within 3 %
                self.spp = float(slope)
        self.t0 = float(np.min(t - n * self.spp))

    def time_of(self, index: float) -> float:
        return self.t0 + index * self.spp + self.offset_s

    def index_of(self, ts: float) -> int:
        return int(round((ts - self.offset_s - self.t0) / self.spp))


# ---------------------------------------------------------------- levels
def a_weighting_sos(fs: int):
    """Digital A-weighting filter (IEC 61672 analog prototype, bilinear transform)."""
    from scipy.signal import bilinear_zpk, zpk2sos
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    w = lambda f: 2 * math.pi * f  # noqa: E731
    zeros = [0.0, 0.0, 0.0, 0.0]
    poles = [-w(f1), -w(f1), -w(f2), -w(f3), -w(f4), -w(f4)]
    k = w(f4) ** 2 * 10 ** (1.9997 / 20)        # 0 dB at 1 kHz
    z, p, kd = bilinear_zpk(zeros, poles, k, fs)
    return zpk2sos(z, p, kd)


class LevelMeter:
    """LAeq (A-weighted) and LZeq (unweighted) over fixed blocks, e.g. 125 ms."""

    def __init__(self, fs: int, interval_s: float = 0.125, offset_db: float = 123.01):
        from scipy.signal import butter, sosfilt_zi
        self.fs = fs
        self.block = int(round(fs * interval_s))
        self.offset_db = offset_db
        self.a_sos = a_weighting_sos(fs)
        self.z_sos = butter(2, 10.0, btype="highpass", fs=fs, output="sos")   # remove DC only
        self.a_zi = sosfilt_zi(self.a_sos) * 0.0
        self.z_zi = sosfilt_zi(self.z_sos) * 0.0
        self.pa = np.empty(0, np.float64)
        self.pz = np.empty(0, np.float64)
        self.block_start: Optional[int] = None
        self.warmup = int(0.5 * fs)                  # filters settle after a (re)start

    def restart(self, start_index: int) -> None:
        """After a gap or reboot: drop the partial block, let the filters settle again."""
        self.pa = np.empty(0)
        self.pz = np.empty(0)
        self.block_start = start_index
        self.warmup = int(0.5 * self.fs)

    def process(self, x: np.ndarray, start_index: int) -> list[tuple[int, float, float]]:
        """Returns (block_start_index, LAeq dB, LZeq dB) for every finished block."""
        from scipy.signal import sosfilt
        if self.block_start is None:
            self.block_start = start_index
        xa, self.a_zi = sosfilt(self.a_sos, x, zi=self.a_zi)
        xz, self.z_zi = sosfilt(self.z_sos, x, zi=self.z_zi)
        if self.warmup > 0:                          # skip the filter start-up transient
            k = min(self.warmup, len(x))
            self.warmup -= k
            xa, xz = xa[k:], xz[k:]
            self.block_start += k
        self.pa = np.concatenate([self.pa, xa.astype(np.float64) ** 2])
        self.pz = np.concatenate([self.pz, xz.astype(np.float64) ** 2])
        out = []
        while len(self.pa) >= self.block:
            la = 10 * math.log10(self.pa[:self.block].mean() + 1e-20) + self.offset_db
            lz = 10 * math.log10(self.pz[:self.block].mean() + 1e-20) + self.offset_db
            out.append((self.block_start, la, lz))
            self.pa, self.pz = self.pa[self.block:], self.pz[self.block:]
            self.block_start += self.block
        return out


# ---------------------------------------------------------------- storage
class RingBuffer:
    """The last few seconds of audio, addressed by absolute sample index."""

    def __init__(self, n: int):
        self.data = np.zeros(n, np.float32)
        self.n = n
        self.end = 0                                 # absolute index after the newest sample

    def write(self, x: np.ndarray, start_index: int) -> None:
        gap = start_index - self.end
        if gap >= self.n:                            # long gap: everything kept is stale
            self.data[:] = 0
            self.end = start_index
        elif gap > 0:                                # short gap -> silence
            self.write(np.zeros(gap, np.float32), self.end)
        for chunk_start in range(0, len(x), self.n):
            chunk = x[chunk_start:chunk_start + self.n]
            i = (start_index + chunk_start) % self.n
            first = min(len(chunk), self.n - i)
            self.data[i:i + first] = chunk[:first]
            self.data[:len(chunk) - first] = chunk[first:]
        self.end = max(self.end, start_index + len(x))

    def read(self, a: int, b: int) -> Optional[np.ndarray]:
        if a < 0 or a < self.end - self.n or b > self.end or b <= a:
            return None
        idx = np.arange(a, b) % self.n
        return self.data[idx].copy()


def write_wav(path: Path, samples: np.ndarray, fs: int) -> None:
    """float samples (-1..1) -> 24-bit mono WAV."""
    ints = np.clip(np.round(samples * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(fs)
        w.writeframes(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


class WavRecorder:
    """Continuous 24-bit WAV in segments + a CSV with one row per frame (like receive_audio.py),
    plus the fitted time of each frame, so the audio can be lined up again later."""

    MAX_FILL_S = 10.0                    # longer gaps start a new file instead of silence

    def __init__(self, out_dir: str, fs: int, segment_minutes: float = 5):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fs = fs
        self.segment_samples = int(segment_minutes * 60 * fs)
        self.wav = None
        self.csv_file = None
        self.n_file = 0

    def _open(self, ts: float) -> None:
        self.close()
        name = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("audio_%Y%m%dT%H%M%S.%fZ")[:-4]
        self.wav = wave.open(str(self.dir / f"{name}.wav"), "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(3)
        self.wav.setframerate(self.fs)
        self.csv_file = open(self.dir / f"{name}.csv", "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["file_sample_start", "n_samples", "esp_first_sample", "esp_t_us",
                           "t_unix_arrival", "t_fitted", "note"])
        self.n_file = 0

    def write(self, pcm: np.ndarray, esp_first: int, esp_t_us, arrival: float, t_fitted: float,
              note: str = "") -> None:
        if self.wav is None or self.n_file >= self.segment_samples:
            self._open(t_fitted)
        self.csv.writerow([self.n_file, len(pcm), esp_first, esp_t_us, f"{arrival:.6f}",
                           f"{t_fitted:.6f}", note])
        self.wav.writeframes(pcm.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        self.n_file += len(pcm)

    def fill(self, n: int, esp_first: int, arrival: float, t_fitted: float) -> None:
        if self.wav is None:
            return
        if n > self.MAX_FILL_S * self.fs:
            self.close()
            return
        self.write(np.zeros(n, np.int32), esp_first, "", arrival, t_fitted, "GAP_FILL")

    def flush(self) -> None:
        if self.csv_file is not None:
            self.csv_file.flush()

    def close(self) -> None:
        if self.wav is not None:
            self.wav.close()
            self.wav = None
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None


def find_serial_port() -> Optional[str]:
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return None


# ---------------------------------------------------------------- pipeline
@dataclass
class ClipRequest:
    t_start: float
    t_end: float
    label: str
    event_uuid: Optional[str]


class AudioPipeline:
    """Everything that happens to the bytes from the ESP32. No serial port, no process:
    tests and scripts/replay_audio.py feed it directly with feed(data, arrival_time).

    Results go out through `emit(kind, payload)`:
      ("level", (ts, laeq, lzeq))   ("clip", row_dict)   ("log", (level, message))
    """

    def __init__(self, emit: Callable[[str, object], None], sample_rate: int = NOMINAL_FS,
                 calibration_offset_db: float = 123.01, level_interval_s: float = 0.125,
                 sync_offset_ms: float = 0.0, record_wav: bool = False,
                 wav_dir: str = "data/audio", segment_minutes: float = 5,
                 clips_enabled: bool = True, clips_dir: str = "data/clips",
                 clip_before_s: float = 2.5, clip_after_s: float = 2.5,
                 ring_seconds: float = 30.0, **_ignored):
        self.emit = emit
        self.fs = sample_rate
        self.parser = FrameParser(sample_rate)
        self.clock = SampleClock(sample_rate, offset_ms=sync_offset_ms)
        self.meter = LevelMeter(sample_rate, level_interval_s, calibration_offset_db)
        self.ring = RingBuffer(int(ring_seconds * sample_rate))
        self.wav = WavRecorder(wav_dir, sample_rate, segment_minutes) if record_wav else None
        self.clips_enabled = clips_enabled
        self.clips_dir = Path(clips_dir)
        self.clip_before, self.clip_after = clip_before_s, clip_after_s
        self.pending: list[ClipRequest] = []
        self.levels: deque = deque(maxlen=int(ring_seconds / level_interval_s))
        self.base: Optional[int] = None      # ESP32 counter value at our index 0
        self.offset_index = 0                # our index of `base` (grows after reboots)
        self.next_index = 0
        self.stream_start = 0
        self.received = 0
        self.last_laeq: Optional[float] = None
        self.clips_saved = 0
        self._text_seen = 0
        self._crc_seen = 0
        self._esp_lost_seen = 0

    # ---- input
    def feed(self, data: bytes, arrival: float) -> None:
        frames = self.parser.feed(data)
        for f in frames:
            self._frame(f, arrival)
        self._report_parser_events()
        if frames:
            self._process_clips()

    def request(self, req: ClipRequest) -> None:
        if self.clips_enabled:
            self.pending.append(req)

    # ---- frames
    def _frame(self, f, arrival: float) -> None:
        n = len(f.samples)
        if self.base is None or f.reboot:              # first frame, reconnect or ESP32 reboot
            if f.reboot:
                self.emit("log", (logging.WARNING, f"ESP32 restarted (counter now {f.first}); "
                                                   "audio timeline restarted"))
            if self.next_index > 0:
                self.offset_index = self.next_index + self.fs     # 1 s hole between runs
            if self.wav is not None:
                self.wav.close()
            self.base = f.first
            self.clock.reset()
            self.meter.restart(self.offset_index)
            self.stream_start = self.offset_index
            self.next_index = self.offset_index
        start = self.offset_index + (f.first - self.base) % 2 ** 32
        if f.gap:
            self.emit("log", (logging.WARNING, f"{f.gap} samples ({1000 * f.gap / self.fs:.0f} ms) "
                                               "lost on the USB link; filled with silence"))
            self.meter.restart(start)
        self.next_index = start + n
        self.received += n
        self.clock.update(arrival, self.next_index)

        x = f.samples.astype(np.float32) / FULL_SCALE
        self.ring.write(x, start)
        if self.wav is not None:
            if f.gap:
                self.wav.fill(f.gap, (f.first - f.gap) % 2 ** 32, arrival,
                              self.clock.time_of(start - f.gap))
            self.wav.write(f.samples, f.first, f.t_us, arrival, self.clock.time_of(start))

        for block_start, la, lz in self.meter.process(x, start):
            ts = self.clock.time_of(block_start + self.meter.block / 2)    # block centre
            self.last_laeq = la
            self.levels.append((ts, la))
            self.emit("level", (ts, round(la, 2), round(lz, 2)))

    def _report_parser_events(self) -> None:
        p = self.parser
        while self._text_seen < len(p.text):
            self.emit("log", (logging.WARNING, f"ESP32 says: {p.text[self._text_seen]!r}"))
            self._text_seen += 1
        if p.crc_errors > self._crc_seen:
            self.emit("log", (logging.WARNING, f"{p.crc_errors - self._crc_seen} corrupted audio "
                                               "frame(s) discarded (CRC)"))
            self._crc_seen = p.crc_errors
        if p.esp_lost > self._esp_lost_seen:
            self.emit("log", (logging.WARNING, f"~{p.esp_lost - self._esp_lost_seen} samples lost "
                                               "inside the ESP32 (I2S overflow?)"))
            self._esp_lost_seen = p.esp_lost

    # ---- clips
    def _process_clips(self) -> None:
        if not self.pending or not self.clock.ready:
            return
        keep = []
        for req in self.pending:
            a, b = self.clock.index_of(req.t_start), self.clock.index_of(req.t_end)
            if b > self.ring.end:                        # the end of the clip isn't here yet
                keep.append(req)
                continue
            audio = self.ring.read(a, b)
            if audio is None:
                why = ("it started before the microphone stream did" if a < self.stream_start
                       else "it is older than the audio buffer (audio.ring_seconds)")
                self.emit("log", (logging.WARNING, f"Clip {req.label} at {iso_utc(req.t_start)} "
                                                   f"skipped: {why}"))
                continue
            self._save_clip(req, audio)
        self.pending = keep

    def _save_clip(self, req: ClipRequest, audio: np.ndarray) -> None:
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        clip_uuid = str(uuid.uuid4())
        stamp = datetime.fromtimestamp(req.t_start, tz=timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = self.clips_dir / f"{req.label}_{stamp}_{clip_uuid[:8]}.wav"
        write_wav(path, audio, self.fs)
        peaks = [la for ts, la in self.levels if req.t_start <= ts <= req.t_end]
        self.clips_saved += 1
        self.emit("clip", {
            "clip_uuid": clip_uuid, "event_uuid": req.event_uuid,
            "t_start": iso_utc(req.t_start), "t_end": iso_utc(req.t_end),
            "file_path": str(path), "sample_rate": self.fs,
            "peak_laeq_db": round(max(peaks), 2) if peaks else None,
            "label": req.label, "label_source": "camera"})

    def status(self) -> dict:
        p = self.parser
        return {"frames": p.frames, "received": self.received, "lost": p.lost,
                "esp_lost": p.esp_lost, "crc_errors": p.crc_errors, "reboots": p.reboots,
                "fs_effective": round(self.clock.fs_effective, 1) if self.clock.ready else None,
                "last_laeq": None if self.last_laeq is None else round(self.last_laeq, 1),
                "clips_saved": self.clips_saved, "pending_clips": len(self.pending)}

    def close(self) -> None:
        if self.wav is not None:
            self.wav.close()


# ---------------------------------------------------------------- the audio process
def _audio_process_main(cfg: dict, out_q, cmd_q, stop_evt) -> None:
    """Runs in its own process: serial port -> AudioPipeline -> out_q."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C is handled by the main program

    def emit(kind, payload):
        out_q.put((kind, payload))

    pipe = AudioPipeline(emit, **cfg)
    port_cfg, baud = cfg.get("port", "auto"), int(cfg.get("baud", 921600))
    stopping_since: Optional[float] = None
    last_status = 0.0
    ser = None
    connected = False
    warned_wait = False

    def handle_commands() -> None:
        nonlocal stopping_since
        while True:
            try:
                cmd, arg = cmd_q.get_nowait()
            except queue.Empty:
                return
            if cmd == "clip":
                pipe.request(ClipRequest(*arg))
            elif cmd == "stop" and stopping_since is None:
                stopping_since = time.time()

    while True:
        handle_commands()
        now = time.time()
        if stopping_since is not None and (
                not pipe.pending or not connected
                or now - stopping_since > pipe.clip_after + 2.0):
            break
        if stop_evt.is_set() and stopping_since is None:
            stopping_since = now
        if now - last_status >= 1.0:
            emit("status", {**pipe.status(), "connected": connected, "port": port_cfg})
            last_status = now
            if pipe.wav is not None:
                pipe.wav.flush()

        if ser is None:
            port = find_serial_port() if port_cfg == "auto" else port_cfg
            if port is None:
                if not warned_wait:
                    emit("log", (logging.WARNING, "Audio: no ESP32 found (/dev/ttyUSB*); waiting"))
                    warned_wait = True
                time.sleep(1.0)
                continue
            try:
                ser = open_stream(port, baud, timeout=0.2)
                connected = True
                warned_wait = False
                pipe.parser = FrameParser(pipe.fs)        # fresh parser after (re)connect
                pipe.base = None
                emit("log", (logging.INFO, f"Audio: AUD1 stream OK on {port} @ {baud}"))
            except (AUD1Error, OSError, Exception) as exc:   # noqa: BLE001 - keep retrying
                if not warned_wait:
                    emit("log", (logging.WARNING, f"Audio: can't open {port}: {exc}"))
                    warned_wait = True
                ser = None
                time.sleep(2.0)
                continue
        try:
            data = ser.read(2048)            # ~32 ms of audio -> fine-grained arrival times
            t = time.time()
            if data:
                pipe.feed(data, t)
        except Exception as exc:             # noqa: BLE001 - unplugged, etc.
            emit("log", (logging.WARNING, f"Audio: lost the ESP32 ({exc}); reconnecting"))
            try:
                ser.close()
            except Exception:                # noqa: BLE001
                pass
            ser, connected = None, False

    if pipe.pending:
        emit("log", (logging.INFO, f"Audio: {len(pipe.pending)} clip(s) skipped at shutdown "
                                   "(their audio had not arrived yet)"))
    if ser is not None:
        ser.close()
    pipe.close()
    emit("status", {**pipe.status(), "connected": False, "port": port_cfg})
    emit("done", None)


class AudioService:
    """Used by main.py. Starts the audio process and forwards its results to the database."""

    def __init__(self, db=None, **cfg):
        self.db = db
        self.cfg = cfg
        self.clip_before = float(cfg.get("clip_before_s", 2.5))
        self.clip_after = float(cfg.get("clip_after_s", 2.5))
        self.clips_enabled = bool(cfg.get("clips_enabled", True))
        ctx = mp.get_context("spawn")        # clean process: no camera/CUDA state copied in
        self.out_q = ctx.Queue()
        self.cmd_q = ctx.Queue()
        self.stop_evt = ctx.Event()
        self.proc = ctx.Process(target=_audio_process_main, name="audio",
                                args=(cfg, self.out_q, self.cmd_q, self.stop_evt), daemon=True)
        self.state: dict = {"connected": False}
        self._done = threading.Event()
        self._drainer = threading.Thread(target=self._drain, name="audio-drain", daemon=True)

    # ---- lifecycle
    def start(self) -> None:
        self.proc.start()
        self._drainer.start()

    def wait_ready(self, timeout: float = 8.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.state.get("connected") and self.state.get("frames", 0) > 0:
                return True
            time.sleep(0.1)
        return False

    def stop(self) -> None:
        self.cmd_q.put(("stop", None))
        self._done.wait(timeout=self.clip_after + 6.0)
        self.proc.join(timeout=3)
        if self.proc.is_alive():
            self.proc.terminate()
        self._drainer.join(timeout=2)

    # ---- requests from the main loop
    def request_event_clip(self, t_pass: float, label: str, event_uuid: str) -> None:
        if self.clips_enabled:
            self.cmd_q.put(("clip", (t_pass - self.clip_before, t_pass + self.clip_after,
                                     label, event_uuid)))

    def request_background_clip(self, t_center: float) -> None:
        if self.clips_enabled:
            self.cmd_q.put(("clip", (t_center - self.clip_before, t_center + self.clip_after,
                                     "background", None)))

    # ---- results from the audio process
    def _drain(self) -> None:
        while True:
            try:
                kind, payload = self.out_q.get(timeout=0.5)
            except queue.Empty:
                if not self.proc.is_alive() and self.proc.exitcode is not None:
                    if self.proc.exitcode != 0:
                        log.error("Audio process exited with code %s", self.proc.exitcode)
                    self._done.set()
                    return
                continue
            if kind == "level" and self.db is not None:
                self.db.add_audio_level(*payload)
            elif kind == "clip":
                if self.db is not None:
                    self.db.add_audio_clip(payload)
                log.info("Audio clip saved: %s", Path(payload["file_path"]).name)
            elif kind == "status":
                self.state = payload
            elif kind == "log":
                level, msg = payload
                log.log(level, msg)
            elif kind == "done":
                self._done.set()
                return

    def status(self) -> str:
        s = self.state
        if not s.get("connected"):
            return "audio: no ESP32"
        lvl = "--" if s.get("last_laeq") is None else f"{s['last_laeq']:.1f}"
        rate = "--" if s.get("fs_effective") is None else f"{s['fs_effective']:.0f}"
        return (f"{lvl} dBA | mic {rate} Hz | lost {s.get('lost', 0)} | crc {s.get('crc_errors', 0)} "
                f"| clips {s.get('clips_saved', 0)}")
