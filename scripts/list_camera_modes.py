"""Diagnose RealSense problems: USB link speed, firmware, and every supported mode.

    python scripts/list_camera_modes.py

If "USB type" says 2.x, the camera is on a slow USB link and only small/slow
modes are available. Use a USB 3 port + cable (try flipping the USB-C plug).
"""

from collections import defaultdict

import pyrealsense2 as rs

ctx = rs.context()
devices = ctx.query_devices()
if len(devices) == 0:
    raise SystemExit("No RealSense camera found. Check the cable and run `lsusb`.")

for dev in devices:
    info = lambda k: dev.get_info(k) if dev.supports(k) else "?"
    usb = info(rs.camera_info.usb_type_descriptor)
    print(f"Camera:   {info(rs.camera_info.name)}")
    print(f"Serial:   {info(rs.camera_info.serial_number)}")
    print(f"Firmware: {info(rs.camera_info.firmware_version)}")
    print(f"USB type: {usb}" + ("   <-- PROBLEM: should be 3.x" if usb.startswith("2") else "   (good)"))

    for sensor in dev.query_sensors():
        modes = defaultdict(set)
        for p in sensor.get_stream_profiles():
            if p.is_video_stream_profile():
                v = p.as_video_stream_profile()
                key = (str(p.stream_type()).split(".")[-1], str(p.format()).split(".")[-1],
                       v.width(), v.height())
                modes[key].add(p.fps())
        print(f"\n  {sensor.get_info(rs.camera_info.name)}")
        for (stream, fmt, w, h), fps in sorted(modes.items(), key=lambda kv: (kv[0][0], -kv[0][2])):
            if fmt in ("bgr8", "z16"):   # the formats our code uses
                print(f"    {stream:6} {fmt:5} {w}x{h}  fps: {sorted(fps)}")
