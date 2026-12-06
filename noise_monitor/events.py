"""Turn frame-by-frame detections into one record per passing vehicle.

While a vehicle is in view we collect, frame by frame:
  * its class votes (car / bus / ...) and confidences
  * its horizontal position in the image (box center, pixels)
  * its distance from the camera (median depth inside the box) and 3D position

A vehicle is COUNTED only if its box center crosses the vertical "counting
line" (by default the middle of the image) and it moved a real distance across
the image. This removes parked cars, half-seen vehicles at the image edge, and
short flickers.

When the vehicle has been gone for `track_timeout_s`, we close the track and
produce ONE VehicleEvent with:
  * t_enter / t_exit     - when it appeared / disappeared
  * t_pass               - when it crossed the counting line. With the camera
                           facing straight across the road this is also the
                           moment of closest approach, i.e. when the
                           microphone should hear it loudest.
  * min_distance_m       - how close it came to the camera
  * speed_kmh            - from a straight-line fit of its 3D positions over time
  * direction            - left_to_right or right_to_left (as seen by the camera)
"""

from __future__ import annotations

import math
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from .camera import Intrinsics
from .detector import Detection


def iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


@dataclass
class VehicleEvent:
    event_uuid: str
    track_id: int
    vehicle_class: str
    class_confidence: float
    t_enter: float
    t_pass: float
    t_exit: float
    min_distance_m: Optional[float]
    speed_kmh: Optional[float]
    direction: str
    n_frames: int

    def to_row(self, session_id: str) -> dict:
        """Row for the vehicle_events table (timestamps as ISO-8601 UTC)."""
        return {
            "event_uuid": self.event_uuid,
            "session_id": session_id,
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "class_confidence": round(self.class_confidence, 3),
            "t_enter": iso_utc(self.t_enter),
            "t_pass": iso_utc(self.t_pass),
            "t_exit": iso_utc(self.t_exit),
            "min_distance_m": None if self.min_distance_m is None else round(self.min_distance_m, 2),
            "speed_kmh": None if self.speed_kmh is None else round(self.speed_kmh, 1),
            "direction": self.direction,
            "n_frames": self.n_frames,
        }


@dataclass
class _Track:
    track_id: int
    first_ts: float
    last_ts: float
    n_frames: int = 0
    conf_sum: dict = field(default_factory=lambda: defaultdict(float))
    votes: dict = field(default_factory=lambda: defaultdict(int))
    positions: list = field(default_factory=list)   # (ts, x, y, z) meters
    pixel_u: list = field(default_factory=list)     # (ts, u) box center, pixels
    best_range: float = math.inf
    best_range_ts: Optional[float] = None
    crossed_ts: Optional[float] = None              # when the center crossed the line


class EventBuilder:
    def __init__(self, intrinsics: Optional[Intrinsics], track_timeout_s: float = 2.5,
                 min_frames: int = 5, depth_roi_fraction: float = 0.4,
                 max_valid_depth_m: float = 20.0, min_speed_points: int = 4,
                 max_speed_kmh: float = 120.0, image_width: Optional[int] = None,
                 count_line_x: float = 0.5, require_line_crossing: bool = True,
                 min_travel_fraction: float = 0.15):
        self.intrinsics = intrinsics
        self.timeout = track_timeout_s
        self.min_frames = min_frames
        self.roi = depth_roi_fraction
        self.max_depth = max_valid_depth_m
        self.min_speed_points = min_speed_points
        self.max_speed_kmh = max_speed_kmh
        # Counting line + stationary filter (both off if image_width is unknown).
        self.image_width = image_width
        self.line_u = None if image_width is None else count_line_x * image_width
        self.require_crossing = require_line_crossing and image_width is not None
        self.min_travel_px = 0 if image_width is None else min_travel_fraction * image_width
        self.active: dict[int, _Track] = {}
        self.dropped = Counter()   # why tracks were not counted (for the status log)

    # -------------------------------------------------------------- per frame
    def update(self, ts: float, detections: list[Detection],
               depth_m: Optional[np.ndarray]) -> list[VehicleEvent]:
        for det in detections:
            tr = self.active.get(det.track_id)
            if tr is None:
                tr = self.active[det.track_id] = _Track(det.track_id, ts, ts)
            tr.last_ts = ts
            tr.n_frames += 1
            tr.votes[det.label] += 1
            tr.conf_sum[det.label] += det.conf

            u, v = det.center
            self._check_crossing(tr, ts, u)
            tr.pixel_u.append((ts, u))

            dist = self.box_depth(depth_m, det.xyxy) if depth_m is not None else None
            if dist is not None and self.intrinsics is not None:
                x, y, z = self.intrinsics.deproject(u, v, dist)
                tr.positions.append((ts, x, y, z))
                rng = math.sqrt(x * x + y * y + z * z)
                if rng < tr.best_range:
                    tr.best_range, tr.best_range_ts = rng, ts

        finished = [tid for tid, tr in self.active.items() if ts - tr.last_ts > self.timeout]
        return self._close(finished)

    def flush(self) -> list[VehicleEvent]:
        """Close every open track (call on shutdown)."""
        return self._close(list(self.active.keys()))

    def counted_ids(self) -> set[int]:
        """Track IDs that have already crossed the counting line (for drawing)."""
        return {tid for tid, tr in self.active.items() if tr.crossed_ts is not None}

    # -------------------------------------------------------------- helpers
    def _check_crossing(self, tr: _Track, ts: float, u: float) -> None:
        if self.line_u is None or tr.crossed_ts is not None or not tr.pixel_u:
            return
        t0, u0 = tr.pixel_u[-1]
        if (u0 - self.line_u) * (u - self.line_u) <= 0 and u != u0:
            # linear interpolation between the two frames for a precise time
            frac = (self.line_u - u0) / (u - u0)
            tr.crossed_ts = t0 + frac * (ts - t0)

    def box_depth(self, depth_m: np.ndarray, xyxy) -> Optional[float]:
        """Median depth (m) of the central part of the box, ignoring holes."""
        h, w = depth_m.shape[:2]
        x1, y1, x2, y2 = xyxy
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * self.roi / 2, (y2 - y1) * self.roi / 2
        xa, xb = int(max(0, cx - hw)), int(min(w, cx + hw))
        ya, yb = int(max(0, cy - hh)), int(min(h, cy + hh))
        if xb <= xa or yb <= ya:
            return None
        patch = depth_m[ya:yb, xa:xb]
        valid = patch[(patch > 0.2) & (patch < self.max_depth)]
        if valid.size < 20:
            return None
        return float(np.median(valid))

    def _close(self, track_ids: list[int]) -> list[VehicleEvent]:
        events = []
        for tid in track_ids:
            tr = self.active.pop(tid)
            reason = self._reject_reason(tr)
            if reason:
                self.dropped[reason] += 1
            else:
                events.append(self._finalize(tr))
        return events

    def _reject_reason(self, tr: _Track) -> Optional[str]:
        if tr.n_frames < self.min_frames:
            return "too_short"
        us = [u for _, u in tr.pixel_u]
        if max(us) - min(us) < self.min_travel_px:
            return "stationary"
        if self.require_crossing and tr.crossed_ts is None:
            return "no_line_crossing"
        return None

    def _finalize(self, tr: _Track) -> VehicleEvent:
        label = max(tr.votes, key=tr.votes.get)
        conf = tr.conf_sum[label] / tr.votes[label]
        speed, vx = self._speed(tr.positions)

        if vx is None and len(tr.pixel_u) >= 2:   # no depth: use pixel motion
            vx = tr.pixel_u[-1][1] - tr.pixel_u[0][1]
        direction = "unknown" if vx is None or abs(vx) < 1e-6 else (
            "left_to_right" if vx > 0 else "right_to_left")

        if tr.crossed_ts is not None:
            t_pass = tr.crossed_ts
        elif tr.best_range_ts is not None:
            t_pass = tr.best_range_ts
        else:
            t_pass = (tr.first_ts + tr.last_ts) / 2
        t_pass = min(max(t_pass, tr.first_ts), tr.last_ts)

        return VehicleEvent(
            event_uuid=str(uuid.uuid4()),
            track_id=tr.track_id,
            vehicle_class=label,
            class_confidence=conf,
            t_enter=tr.first_ts,
            t_pass=t_pass,
            t_exit=tr.last_ts,
            min_distance_m=None if math.isinf(tr.best_range) else tr.best_range,
            speed_kmh=speed,
            direction=direction,
            n_frames=tr.n_frames,
        )

    def _speed(self, positions: list) -> tuple[Optional[float], Optional[float]]:
        """Fit x(t), y(t), z(t) with straight lines; slope = velocity (m/s).

        A line fit over many points is much less noisy than subtracting two
        positions, because depth on a single frame can jump around.
        """
        if len(positions) < self.min_speed_points:
            return None, None
        arr = np.asarray(positions, dtype=np.float64)
        t = arr[:, 0] - arr[0, 0]
        if t[-1] - t[0] < 0.3:          # too short to trust
            return None, None
        vx = np.polyfit(t, arr[:, 1], 1)[0]
        vy = np.polyfit(t, arr[:, 2], 1)[0]
        vz = np.polyfit(t, arr[:, 3], 1)[0]
        kmh = math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6
        if kmh > self.max_speed_kmh:
            return None, vx
        return kmh, vx
