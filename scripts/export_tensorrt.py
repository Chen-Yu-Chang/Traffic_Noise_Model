"""Build a TensorRT engine from a YOLO model. Run this ON THE JETSON.

An engine is built for the exact GPU + TensorRT version it runs on, so it
cannot be built on a laptop and copied over. Takes a few minutes.

    python scripts/export_tensorrt.py                    # yolo11n, FP16
    python scripts/export_tensorrt.py --model yolo11s.pt
"""

import argparse
import os
import shutil
from pathlib import Path

# Never let Ultralytics pip-install TensorRT/CUDA from PyPI on a Jetson: use JetPack's.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

try:
    import tensorrt  # noqa: F401
except ImportError:
    raise SystemExit("TensorRT's Python package is not visible. Install JetPack's version:\n"
                     "  sudo apt install python3-libnvinfer python3-libnvinfer-dev\n"
                     "and make sure the venv was created with --system-site-packages.")

from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo11n.pt", help="downloaded automatically if missing")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out-dir", default="models")
args = ap.parse_args()

model = YOLO(args.model)
engine_path = model.export(format="engine", half=True, imgsz=args.imgsz, device=0)

out_dir = Path(args.out_dir)
out_dir.mkdir(exist_ok=True)
target = out_dir / Path(engine_path).name
shutil.move(engine_path, target)
print(f"\nEngine saved to {target}\nSet detector.model in config.yaml to this path.")
