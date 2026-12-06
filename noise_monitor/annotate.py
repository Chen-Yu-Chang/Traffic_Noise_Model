"""Draw boxes, track IDs, the counting line and a clock onto a frame.

Used for the live window (--show) and for the recorded video, so you can check
the results afterwards: find an event's t_pass in vehicle_events.csv, then look
for the same time in the video's top-left clock.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

import cv2

COLORS = {"car": (0, 200, 0), "bus": (0, 140, 255), "truck": (0, 0, 255),
          "bicycle": (255, 200, 0), "motorcycle": (255, 0, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, org, scale, bg, fg=(255, 255, 255)):
    """Text on a filled background box, readable on any scene."""
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(txt, FONT, scale, thick)
    x, y = org
    pad = max(2, int(3 * scale))
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + base), bg, -1)
    cv2.putText(img, txt, (x, y), FONT, scale, fg, thick, cv2.LINE_AA)


def annotate(frame_bgr, detections, ts: float, line_u: Optional[float] = None,
             counted: Optional[set] = None, status: str = ""):
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    s = w / 848.0                                 # scale text with resolution
    counted = counted or set()

    # counting line (dashed yellow)
    if line_u is not None:
        x = int(line_u)
        for y in range(0, h, 16):
            cv2.line(img, (x, y), (x, min(h, y + 8)), (0, 230, 255), max(1, int(2 * s)))

    for d in detections:
        x1, y1, x2, y2 = map(int, d.xyxy)
        c = COLORS.get(d.label, (200, 200, 200))
        is_counted = d.track_id in counted
        cv2.rectangle(img, (x1, y1), (x2, y2), c, max(1, int((3 if is_counted else 2) * s)))
        label = f"#{d.track_id} {d.label} {d.conf:.2f}" + ("  COUNTED" if is_counted else "")
        _text(img, label, (x1 + 2, max(int(16 * s), y1 - int(6 * s))), 0.5 * s, c, (0, 0, 0))

    utc = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    local = time.strftime("%H:%M:%S", time.localtime(ts))
    _text(img, f"UTC {utc}  (local {local})", (int(10 * s), int(24 * s)), 0.6 * s, (0, 0, 0))
    if status:
        _text(img, status, (int(10 * s), h - int(10 * s)), 0.5 * s, (0, 0, 0))
    return img
