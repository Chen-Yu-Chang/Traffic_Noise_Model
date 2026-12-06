"""Optional video recording for labeling and validation (collect mode only).

Each segment is saved as an .mp4 plus a .csv listing the exact timestamp of
every frame. The .csv is what lets you line video frames up with audio later;
the frame rate stored inside an mp4 is only approximate.
"""

from __future__ import annotations

import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

log = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, out_dir: str, fps: int, segment_minutes: float = 5, scale: float = 0.5):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.segment_s = segment_minutes * 60
        self.scale = scale
        self.writer = None
        self.csv_file = None
        self.csv = None
        self.segment_start = 0.0
        self.frame_in_segment = 0

    def _open(self, ts: float, shape) -> None:
        self.close()
        name = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        h, w = shape[:2]
        size = (int(w * self.scale), int(h * self.scale))
        path = self.out_dir / f"seg_{name}.mp4"
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
        self.csv_file = open(self.out_dir / f"seg_{name}.csv", "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["frame_in_segment", "ts_unix"])
        self.segment_start = time.monotonic()
        self.frame_in_segment = 0
        self.size = size
        log.info("Recording video segment %s", path)

    def write(self, ts: float, bgr) -> None:
        if self.writer is None or time.monotonic() - self.segment_start > self.segment_s:
            self._open(ts, bgr.shape)
        frame = bgr if self.scale == 1 else cv2.resize(bgr, self.size)
        self.writer.write(frame)
        self.csv.writerow([self.frame_in_segment, f"{ts:.3f}"])
        self.frame_in_segment += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
