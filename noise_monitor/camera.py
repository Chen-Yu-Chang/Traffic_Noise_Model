"""Intel RealSense D455 capture.

Gives you, for every frame:
  * a color image (BGR, ready for OpenCV / YOLO)
  * a depth image in METERS, aligned to the color image pixel-by-pixel
  * a timestamp in seconds since 1970 (UTC), on the same clock as the Jetson

The timestamp matters a lot: it is how we later match a vehicle seen by the
camera with the sound recorded by the ESP32.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Intrinsics:
    """Pinhole camera model: converts a pixel + depth into a 3D point."""

    fx: float
    fy: float
    ppx: float
    ppy: float

    def deproject(self, u: float, v: float, depth_m: float) -> tuple[float, float, float]:
        """Pixel (u, v) at distance depth_m -> (x, y, z) in meters.

        x = right, y = down, z = forward (straight out of the camera).
        """
        x = (u - self.ppx) / self.fx * depth_m
        y = (v - self.ppy) / self.fy * depth_m
        return x, y, depth_m


@dataclass
class Frame:
    index: int
    ts: float                         # seconds since epoch (UTC)
    color: np.ndarray                 # H x W x 3, uint8, BGR
    depth_m: Optional[np.ndarray]     # H x W, float32 meters (0 = no reading)


class D455Camera:
    def __init__(self, width: int = 848, height: int = 480, fps: int = 30,
                 enable_depth: bool = True):
        self.width, self.height, self.fps = width, height, fps
        self.enable_depth = enable_depth
        self.pipeline = None
        self.align = None
        self.depth_scale = 0.001
        self.intrinsics: Optional[Intrinsics] = None
        self._index = 0
        self._clock_warned = False

    # ------------------------------------------------------------------ setup
    def start(self) -> None:
        import pyrealsense2 as rs  # imported here so tests can run without it

        self._rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        if self.enable_depth:
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        profile = self.pipeline.start(cfg)
        device = profile.get_device()
        log.info("RealSense: %s (serial %s)", device.get_info(rs.camera_info.name),
                 device.get_info(rs.camera_info.serial_number))

        # Ask the camera to report timestamps on the Jetson's clock.
        for sensor in device.query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)

        if self.enable_depth:
            self.depth_scale = device.first_depth_sensor().get_depth_scale()
            self.align = rs.align(rs.stream.color)  # depth pixels line up with color pixels

        ci = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = Intrinsics(fx=ci.fx, fy=ci.fy, ppx=ci.ppx, ppy=ci.ppy)

        # Let auto-exposure settle before we use frames.
        for _ in range(30):
            self.pipeline.wait_for_frames()
        log.info("Camera started: %dx%d @ %d fps, depth=%s", self.width, self.height,
                 self.fps, self.enable_depth)

    # ------------------------------------------------------------------ read
    def read(self, timeout_ms: int = 5000) -> Frame:
        rs = self._rs
        frames = self.pipeline.wait_for_frames(timeout_ms)
        arrival = time.time()
        if self.align is not None:
            frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("No color frame received")
        color = np.asanyarray(color_frame.get_data()).copy()

        depth_m = None
        if self.enable_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth_raw = np.asanyarray(depth_frame.get_data())
                depth_m = depth_raw.astype(np.float32) * self.depth_scale

        ts = arrival
        if frames.get_frame_timestamp_domain() == rs.timestamp_domain.global_time:
            cam_ts = frames.get_timestamp() / 1000.0
            # Sanity check: trust the camera clock only if it agrees with the Jetson.
            if abs(cam_ts - arrival) < 1.0:
                ts = cam_ts
            elif not self._clock_warned:
                log.warning("Camera timestamp disagrees with system clock by %.2fs; "
                            "using arrival time instead", cam_ts - arrival)
                self._clock_warned = True

        self._index += 1
        return Frame(index=self._index, ts=ts, color=color, depth_m=depth_m)

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
            log.info("Camera stopped")
