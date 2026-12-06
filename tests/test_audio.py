"""Audio pipeline tests: AUD1 frames (teammate's ESP32 firmware), clock, dB, clips.

Includes a 6.5 s piece of a REAL recording from the ESP32 (tests/data/aud1_clap_clip.*,
from av_sync_test.py on 2026-11-23) with claps at known times.
"""

import csv
import os
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from noise_monitor.aud1 import FLAG_BOOT, FrameParser, encode_frame
from noise_monitor.audio import (AudioPipeline, LevelMeter, RingBuffer, SampleClock)

FS = 16000
REF_AMP = 10 ** (-26 / 20)        # INMP441: this sine amplitude = 94 dB SPL
DATA = Path(__file__).parent / "data"


def sine(freq, amp, seconds, fs=FS):
    t = np.arange(int(seconds * fs)) / fs
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def frames_of(audio, n=256, start=0, drop=(), first_flags=FLAG_BOOT):
    """Audio -> list of (frame_bytes, index_after_frame); `drop` = frame numbers lost."""
    out = []
    for k in range(len(audio) // n):
        if k in drop:
            continue
        flags = first_flags if k == 0 else 0
        out.append((encode_frame(start + k * n, audio[k * n:(k + 1) * n], t_us=k * 16000,
                                 flags=flags), (k + 1) * n))
    return out


class Collector:
    def __init__(self):
        self.levels, self.clips, self.logs = [], [], []

    def __call__(self, kind, payload):
        {"level": self.levels, "clip": self.clips, "log": self.logs}[kind].append(payload)


def feed_realtime(pipe, frames, t0, fs_true=FS, jitter_ms=0.0, seed=0):
    rng = np.random.default_rng(seed)
    for data, end_idx in frames:
        delay = 0.004 + (rng.exponential(jitter_ms / 1000) if jitter_ms else 0)
        pipe.feed(data, t0 + end_idx / fs_true + delay)


# ---------------------------------------------------------------- protocol
def test_aud1_roundtrip_and_crc():
    x = (np.arange(256) - 128).astype(np.int32) * 1000
    frame = encode_frame(42, x, t_us=7, flags=0)
    assert len(frame) == 16 + 4 * 256 + 2 == 1042           # matches the firmware comment
    (f,) = FrameParser().feed(frame)
    assert f.first == 42 and f.t_us == 7 and np.array_equal(f.samples, x)
    bad = bytearray(frame)
    bad[100] ^= 0x01
    p = FrameParser()
    assert p.feed(bytes(bad)) == [] and p.crc_errors == 1


def test_parser_handles_boot_text_split_reads_gaps_and_reboot():
    a = sine(500, 0.1, 0.5)
    fr = [d for d, _ in frames_of(a)]                       # 31 frames
    stream = b"ets Jun  8 2016 boot log text\r\n" + b"".join(fr[:10]) + b"".join(fr[12:20])
    stream += encode_frame(0, a[:256], flags=FLAG_BOOT)    # ESP32 rebooted
    p = FrameParser()
    got = []
    for i in range(0, len(stream), 333):                    # odd-sized reads
        got += p.feed(stream[i:i + 333])
    assert len(got) == 19
    assert got[10].gap == 2 * 256 and p.lost == 512
    assert got[-1].reboot and p.reboots == 1
    assert any("boot log" in t for t in p.text)


# ---------------------------------------------------------------- clock
def test_clock_measures_real_sample_rate_despite_jitter():
    rng = np.random.default_rng(1)
    clock = SampleClock(FS, offset_ms=0)
    t0, fs_true = 1_700_000_000.0, 16045.0                  # ESP32 runs a bit fast
    for k in range(1, 60 * 62):                             # 60 s of 256-sample frames
        end = k * 256
        clock.update(t0 + end / fs_true + 0.003 + rng.exponential(0.006), end)
    assert abs(clock.fs_effective - fs_true) < 2
    for idx in (0, 30 * fs_true, 59 * fs_true):             # error along the whole minute
        assert abs(clock.time_of(idx) - (t0 + idx / fs_true + 0.003)) < 0.003


def test_sync_offset_shifts_audio_time():
    a, b = SampleClock(FS), SampleClock(FS, offset_ms=-60)
    for c in (a, b):
        for k in range(1, 400):
            c.update(1000.0 + k * 256 / FS, k * 256)
    assert abs((b.time_of(5000) - a.time_of(5000)) + 0.060) < 1e-9
    assert b.index_of(b.time_of(5000)) == 5000


# ---------------------------------------------------------------- levels + buffer
def test_level_meter_matches_datasheet_reference():
    out = LevelMeter(FS, 0.125, offset_db=123.01).process(sine(1000, REF_AMP, 2.0), 0)
    assert abs(np.median([o[1] for o in out]) - 94.0) < 0.3
    assert abs(np.median([o[2] for o in out]) - 94.0) < 0.3


def test_a_weighting_cuts_low_frequencies():
    out = LevelMeter(FS, 0.125, offset_db=123.01).process(sine(100, REF_AMP, 2.0), 0)
    assert abs(np.median([o[1] for o in out]) - (94.0 - 19.1)) < 0.7   # A(100 Hz) = -19.1 dB
    assert abs(np.median([o[2] for o in out]) - 94.0) < 0.5


def test_ring_buffer_gap_and_wraparound():
    r = RingBuffer(1000)
    r.write(np.ones(600, np.float32), 0)
    r.write(np.full(300, 2, np.float32), 800)              # 200-sample gap
    seg = r.read(550, 850)
    assert seg[:50].tolist() == [1] * 50 and seg[50:250].tolist() == [0] * 200
    assert seg[250:].tolist() == [2] * 50
    assert r.read(0, 50) is None
    r.write(np.full(10, 3, np.float32), 50_000)             # very long gap
    assert r.read(49_990, 50_010).tolist() == [0] * 10 + [3] * 10


# ---------------------------------------------------------------- pipeline
def street_audio(seconds=12.0, car_at=6.0):
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * FS)) / FS
    x = 0.0005 * rng.standard_normal(len(t))
    env = np.exp(-((t - car_at) / 0.8) ** 2)
    x += 0.05 * env * np.sin(2 * np.pi * 300 * t) * (1 + 0.3 * rng.standard_normal(len(t)))
    return x.astype(np.float32)


def test_pipeline_levels_line_up_and_event_clip_is_cut(tmp_path):
    t0, fs_true = 1_700_000_000.0, 16030.0
    c = Collector()
    pipe = AudioPipeline(c, clips_dir=str(tmp_path / "clips"))
    # The ESP32 samples at fs_true, so "6 s into the audio" is 6*FS/fs_true s of real time.
    car_time = t0 + 6.0 * FS / fs_true + 0.004
    pipe.request(__import__("noise_monitor.audio", fromlist=["ClipRequest"]).ClipRequest(
        car_time - 2.5, car_time + 2.5, "car", "11111111-1111-1111-1111-111111111111"))
    feed_realtime(pipe, frames_of(street_audio()), t0, fs_true=fs_true, jitter_ms=5)

    assert 85 <= len(c.levels) <= 97                        # ~8 per second
    loudest_ts = max(c.levels, key=lambda r: r[1])[0]
    assert abs(loudest_ts - car_time) < 0.1
    (clip,) = c.clips
    assert clip["label"] == "car" and clip["event_uuid"].startswith("1111")
    with wave.open(clip["file_path"]) as w:
        assert w.getframerate() == FS and w.getsampwidth() == 3
        assert abs(w.getnframes() - 5 * fs_true) < 0.01 * FS
        audio = np.frombuffer(w.readframes(w.getnframes()), np.uint8)
    assert clip["peak_laeq_db"] == pytest.approx(max(r[1] for r in c.levels), abs=0.01)


def test_lost_frames_keep_timeline_and_wav_length(tmp_path):
    t0 = 1_700_000_000.0
    c = Collector()
    pipe = AudioPipeline(c, record_wav=True, wav_dir=str(tmp_path / "wav"), clips_enabled=False)
    audio = street_audio()
    feed_realtime(pipe, frames_of(audio, drop={100, 101, 102}), t0)
    pipe.close()
    assert pipe.status()["lost"] == 3 * 256
    assert any("lost on the USB link" in m for _, m in c.logs)
    loudest_ts = max(c.levels, key=lambda r: r[1])[0]
    assert abs(loudest_ts - (t0 + 6.0)) < 0.1               # still aligned after the gap
    (wav_path,) = (tmp_path / "wav").glob("*.wav")
    with wave.open(str(wav_path)) as w:                     # gap filled -> full length
        assert w.getnframes() == (len(audio) // 256) * 256
    rows = list(csv.DictReader(open(wav_path.with_suffix(".csv"))))
    assert any(r["note"] == "GAP_FILL" for r in rows)


def test_background_clip_waits_for_future_audio(tmp_path):
    from noise_monitor.audio import ClipRequest
    t0 = 1_700_000_000.0
    c = Collector()
    pipe = AudioPipeline(c, clips_dir=str(tmp_path / "c"))
    fr = frames_of(street_audio(seconds=8, car_at=100))
    half = len(fr) // 2
    feed_realtime(pipe, fr[:half], t0)
    pipe.request(ClipRequest(t0 + 1.0, t0 + 6.0, "background", None))
    assert c.clips == []
    feed_realtime(pipe, fr[half:], t0)
    assert len(c.clips) == 1 and c.clips[0]["event_uuid"] is None


def test_real_esp32_recording_claps_line_up():
    """Real AUD1 bytes + real read times from the Jetson: loud 125 ms blocks must sit on
    the clap onsets found by av_sync_test.py (3.073 s and 6.519 s after the first video frame)."""
    raw = (DATA / "aud1_clap_clip.bin").read_bytes()
    chunks = list(csv.DictReader(open(DATA / "aud1_clap_clip_chunks.csv")))
    info = next(csv.DictReader(open(DATA / "aud1_clap_clip_info.csv")))
    t_video0 = float(info["first_video_frame_ts"])
    c = Collector()
    pipe = AudioPipeline(c, clips_enabled=False)
    pos = 0
    for r in chunks:
        n = int(r["n_bytes"])
        pipe.feed(raw[pos:pos + n], float(r["t_unix_after_read"]))
        pos += n
    st = pipe.status()
    assert st["crc_errors"] == 0 and st["lost"] == 0
    assert 15950 < st["fs_effective"] < 16100
    floor = np.median([la for _, la, _ in c.levels])
    for onset in (3.073, 6.519):
        near = [la for ts, la, _ in c.levels if abs(ts - t_video0 - onset) < 0.13]
        assert max(near) > floor + 20, f"no loud block at the clap {onset} s"


def test_audio_service_runs_in_its_own_process_with_a_fake_esp32(tmp_path):
    """Full path: separate process + pyserial + AUD1, using a pseudo-terminal as the ESP32."""
    pytest.importorskip("serial")
    from noise_monitor.audio import AudioService

    class FakeDB:
        def __init__(self):
            self.levels, self.clips = [], []

        def add_audio_level(self, *a):
            self.levels.append(a)

        def add_audio_clip(self, row):
            self.clips.append(row)

    master, slave = os.openpty()
    port = os.ttyname(slave)
    os.close(slave)                       # the audio process opens it by name
    stop = threading.Event()
    audio = sine(1000, REF_AMP, 20.0)

    def esp32():
        k = 0
        while not stop.is_set() and (k + 1) * 256 <= len(audio):
            try:
                os.write(master, encode_frame(k * 256, audio[k * 256:(k + 1) * 256]))
            except OSError:
                pass
            k += 1
            time.sleep(256 / FS)
    th = threading.Thread(target=esp32, daemon=True)
    th.start()

    db = FakeDB()
    svc = AudioService(db=db, port=port, clips_dir=str(tmp_path / "clips"), clip_before_s=1.0,
                       clip_after_s=1.0)
    svc.start()
    assert svc.wait_ready(10), "audio process did not connect"
    time.sleep(2.5)
    svc.request_event_clip(time.time() - 1.5, "car", None)
    time.sleep(1.5)
    svc.stop()
    stop.set()
    th.join()
    os.close(master)
    assert svc.state.get("crc_errors") == 0
    assert len(db.levels) > 15
    assert abs(np.median([r[1] for r in db.levels]) - 94.0) < 0.5
    assert len(db.clips) == 1 and Path(db.clips[0]["file_path"]).exists()
