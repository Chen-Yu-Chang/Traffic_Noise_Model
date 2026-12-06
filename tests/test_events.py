"""Checks the vehicle-event logic with a fake car (no camera or GPU needed).

    python -m pytest tests -q
"""

import numpy as np

from noise_monitor.camera import Intrinsics
from noise_monitor.detector import Detection
from noise_monitor.events import EventBuilder

INTR = Intrinsics(fx=420.0, fy=420.0, ppx=424.0, ppy=240.0)
W, H = 848, 480


def fake_pass(speed_kmh=30.0, depth=10.0, fps=15.0, label="car", track_id=1, noise=0.0):
    """Simulate a vehicle driving left->right, `depth` meters in front of the camera."""
    rng = np.random.default_rng(0)
    v = speed_kmh / 3.6
    frames = []
    t = 1_700_000_000.0
    x = -7.0
    while x < 7.0:
        u = INTR.ppx + INTR.fx * x / depth
        box = (u - 60, 200.0, u + 60, 280.0)
        depth_img = np.zeros((H, W), np.float32)
        x1, x2 = int(max(0, box[0])), int(min(W, box[2]))
        depth_img[200:280, x1:x2] = depth + rng.normal(0, noise, (80, x2 - x1)) if noise else depth
        dets = [Detection(track_id, label, 0.8, box)] if 0 < u < W else []
        frames.append((t, dets, depth_img))
        t += 1 / fps
        x += v / fps
    return frames, t


def run(frames, end_t, **kw):
    kw.setdefault("image_width", W)
    b = EventBuilder(INTR, **kw)
    events = []
    for ts, dets, depth in frames:
        events += b.update(ts, dets, depth)
    events += b.update(end_t + 5, [], None)   # long gap -> track closes
    return events


def test_speed_direction_and_distance():
    frames, end_t = fake_pass(speed_kmh=30, depth=10)
    events = run(frames, end_t)
    assert len(events) == 1
    e = events[0]
    assert e.vehicle_class == "car"
    assert e.direction == "left_to_right"
    assert abs(e.speed_kmh - 30) < 1.0
    assert abs(e.min_distance_m - 10) < 0.2
    assert e.t_enter <= e.t_pass <= e.t_exit


def test_noisy_depth_still_reasonable():
    frames, end_t = fake_pass(speed_kmh=40, depth=8, noise=0.3)
    e = run(frames, end_t)[0]
    assert abs(e.speed_kmh - 40) < 4.0


def test_short_track_is_ignored():
    frames, end_t = fake_pass()
    events = run(frames[:3], end_t, min_frames=5)
    assert events == []


def test_majority_vote_on_class():
    frames, end_t = fake_pass(label="bus")
    # first two frames mislabeled as truck
    for ts, dets, _ in frames[:2]:
        for d in dets:
            d.label = "truck"
    assert run(frames, end_t)[0].vehicle_class == "bus"


def test_no_depth_still_gives_direction():
    frames, end_t = fake_pass()
    frames = [(ts, dets, None) for ts, dets, _ in frames]
    e = run(frames, end_t)[0]
    assert e.speed_kmh is None and e.min_distance_m is None
    assert e.direction == "left_to_right"


def test_row_format():
    frames, end_t = fake_pass()
    row = run(frames, end_t)[0].to_row("00000000-0000-0000-0000-000000000000")
    assert row["t_pass"].endswith("+00:00")
    assert set(row) >= {"event_uuid", "session_id", "vehicle_class", "speed_kmh"}


def test_t_pass_is_line_crossing_time():
    frames, end_t = fake_pass(speed_kmh=30, depth=10)
    e = run(frames, end_t)[0]
    # car is at x = 0 m (image center) exactly halfway through its 14 m path
    t_center = frames[0][0] + 7.0 / (30 / 3.6)
    assert abs(e.t_pass - t_center) < 0.07


def test_parked_car_is_not_counted():
    b = EventBuilder(INTR, image_width=W)
    t = 1_700_000_000.0
    for k in range(100):   # same box for ~7 s, small jitter
        u = 300 + (k % 3)
        b.update(t + k / 15, [Detection(5, "car", 0.9, (u - 60, 200, u + 60, 280))], None)
    events = b.update(t + 20, [], None)
    assert events == [] and b.dropped["stationary"] == 1


def test_vehicle_that_does_not_reach_the_line_is_not_counted():
    frames, end_t = fake_pass()
    left_half = [(ts, [d for d in dets if d.center[0] < 380], dep) for ts, dets, dep in frames]
    b = EventBuilder(INTR, image_width=W)
    for ts, dets, dep in left_half:
        b.update(ts, dets, dep)
    assert b.update(end_t + 5, [], None) == []
    assert b.dropped["no_line_crossing"] == 1


def test_short_gap_does_not_split_one_vehicle():
    frames, end_t = fake_pass(speed_kmh=10)   # 5 s in view, reaches the center at ~2.5 s
    # vehicle hidden (e.g. behind a bus) for 1.5 s before it reaches the center
    gap_start = frames[0][0] + 0.8
    frames = [(ts, [] if gap_start < ts < gap_start + 1.5 else dets, dep)
              for ts, dets, dep in frames]
    events = run(frames, end_t, track_timeout_s=2.5)
    assert len(events) == 1


def test_counting_can_be_disabled():
    frames, end_t = fake_pass()
    left_half = [(ts, [d for d in dets if d.center[0] < 380], dep) for ts, dets, dep in frames]
    events = run(left_half, end_t, require_line_crossing=False)
    assert len(events) == 1
