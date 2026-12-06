"""YOLO vehicle detection + multi-object tracking (Ultralytics).

Each detection carries a track_id that stays the same while the same vehicle
is in view, so we can follow one bus across many frames.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class Detection:
    track_id: int
    label: str                                   # e.g. "car", "bus"
    conf: float
    xyxy: tuple[float, float, float, float]      # box corners in pixels

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


class VehicleDetector:
    def __init__(self, model: str, fallback_model: str, classes: dict[int, str],
                 imgsz: int = 640, conf: float = 0.35, iou: float = 0.5,
                 tracker: str = "bytetrack.yaml"):
        # Stop Ultralytics from pip-installing packages on its own. On a Jetson that
        # can replace the JetPack TensorRT/CUDA libraries with incompatible PyPI ones.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO

        # The GPU is used through CUDA (part of JetPack). If this is False, PyTorch
        # was installed as a CPU-only build and YOLO will be ~10x slower.
        if torch.cuda.is_available():
            self.device = 0
            log.info("CUDA OK: running YOLO on GPU (%s)", torch.cuda.get_device_name(0))
        else:
            self.device = "cpu"
            log.warning("CUDA NOT available: YOLO is running on the CPU. Install the "
                        "Jetson PyTorch wheel (see README).")

        path = model
        if not Path(model).exists():
            log.warning("Model %s not found -> using %s (slower; build the TensorRT "
                        "engine with scripts/export_tensorrt.py)", model, fallback_model)
            path = fallback_model
        self.model = YOLO(path, task="detect")
        self.class_map = {int(k): v for k, v in classes.items()}
        self.imgsz, self.conf, self.iou, self.tracker = imgsz, conf, iou, tracker
        log.info("Detector ready: %s, classes=%s", path, list(self.class_map.values()))

    def track(self, bgr_image) -> list[Detection]:
        results = self.model.track(
            bgr_image,
            persist=True,                       # keep track IDs between calls
            tracker=self.tracker,
            classes=list(self.class_map.keys()),
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:   # nothing tracked in this frame
            return []

        ids = boxes.id.int().cpu().tolist()
        cls = boxes.cls.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        xyxy = boxes.xyxy.cpu().tolist()

        return [
            Detection(track_id=i, label=self.class_map.get(c, str(c)), conf=float(p),
                      xyxy=tuple(float(v) for v in b))
            for i, c, p, b in zip(ids, cls, confs, xyxy)
        ]
