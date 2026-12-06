"""Step-1 check: is the D455 working? Prints frame rate and the depth at the image center.

    python scripts/test_camera.py                             # 848x480 @ 30 fps
    python scripts/test_camera.py --width 640 --height 480 --fps 15
    python scripts/test_camera.py --show                      # also opens a window (needs a monitor)

If it fails with "Couldn't resolve requests", run scripts/list_camera_modes.py.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.camera import D455Camera  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--show", action="store_true")
ap.add_argument("--seconds", type=float, default=10)
ap.add_argument("--width", type=int, default=848)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--fps", type=int, default=30)
args = ap.parse_args()

cam = D455Camera(args.width, args.height, args.fps)
try:
    cam.start()
except RuntimeError as exc:
    raise SystemExit(f"\nCamera failed to start: {exc}\n"
                     f"Requested {args.width}x{args.height} @ {args.fps} fps (color + depth).\n"
                     "Run `python scripts/list_camera_modes.py` to see the USB link speed "
                     "and which modes this camera supports right now.")
print("Intrinsics:", cam.intrinsics)
t0, n, last_ts = time.time(), 0, None
try:
    while time.time() - t0 < args.seconds:
        f = cam.read()
        n += 1
        if n % 30 == 0:
            h, w = f.depth_m.shape
            center = f.depth_m[h // 2 - 5:h // 2 + 5, w // 2 - 5:w // 2 + 5]
            valid = center[center > 0]
            d = f"{valid.mean():.2f} m" if valid.size else "no reading"
            gap = "" if last_ts is None else f", frame gap {1000 * (f.ts - last_ts):.0f} ms"
            print(f"frame {f.index}: center depth {d}, clock offset "
                  f"{1000 * (f.ts - time.time()):+.0f} ms{gap}")
        last_ts = f.ts
        if args.show:
            import cv2
            cv2.imshow("color", f.color)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    elapsed = time.time() - t0   # measured BEFORE stop(), which can take ~1-2 s
    cam.stop()
print(f"Average {n / elapsed:.1f} fps")
