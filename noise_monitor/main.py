"""Main loop on the Jetson: camera -> YOLO tracking -> vehicle events -> database,
plus (in a background thread) ESP32 microphone -> dB levels, WAV files, clips.

Run:
    python -m noise_monitor.main --mode collect --show
    python -m noise_monitor.main --mode predict

Stop with Ctrl+C; open tracks are closed and saved before exit.
"""

from __future__ import annotations

import argparse
import logging
import signal
import time

from .camera import D455Camera
from .config import load_config
from .database import Database
from .detector import VehicleDetector
from .events import EventBuilder
from .annotate import annotate
from .audio import AudioService

log = logging.getLogger("noise_monitor")


def main() -> None:
    ap = argparse.ArgumentParser(description="Street Noise Monitor - Jetson vision node")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["collect", "predict"], default="collect")
    ap.add_argument("--show", action="store_true", help="show a live window (needs a monitor)")
    ap.add_argument("--notes", default=None, help="free text saved with the session")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)

    stop = {"flag": False}
    def handle_signal(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    cam_cfg, det_cfg, ev_cfg = cfg["camera"], cfg["detector"], cfg["events"]
    db_cfg, rec_cfg, site = cfg["database"], cfg["recording"], cfg["site"]

    camera = D455Camera(cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"],
                        cam_cfg["enable_depth"])
    camera.start()

    detector = VehicleDetector(det_cfg["model"], det_cfg["fallback_model"], det_cfg["classes"],
                               det_cfg["imgsz"], det_cfg["conf"], det_cfg["iou"],
                               det_cfg["tracker"])
    builder = EventBuilder(camera.intrinsics, image_width=cam_cfg["width"], **ev_cfg)

    db = Database(db_cfg["local_path"], db_cfg["postgres_dsn"], db_cfg["sync_interval_s"],
                  db_cfg["batch_size"])
    db.start_session(args.mode, site.get("location_name", ""), site.get("latitude"),
                     site.get("longitude"), args.notes)

    # Microphone (ESP32 over USB, AUD1 frames). Runs in its own process.
    audio = None
    a_cfg = dict(cfg.get("audio", {}))
    background_every = a_cfg.get("background_every_s", 0)
    if a_cfg.get("enabled", False):
        if args.mode != "collect":             # predict mode: levels only, no files
            a_cfg["record_wav"] = False
            a_cfg["clips_enabled"] = False
        audio = AudioService(db=db, **a_cfg)
        audio.start()
        if not audio.wait_ready(8.0):            # let the mic start before the camera counts
            log.warning("No audio from the ESP32 yet (plugged in? receive_audio.py still "
                        "running?). Continuing; it connects automatically when available.")

    recorder = None
    if rec_cfg["video"] and args.mode == "collect":
        from .recorder import VideoRecorder
        recorder = VideoRecorder(rec_cfg["video_dir"], cam_cfg["fps"],
                                 rec_cfg["segment_minutes"], rec_cfg["video_scale"])

    every_n = max(1, int(det_cfg["process_every_n_frames"]))
    n_processed, n_events, t_stats = 0, 0, time.monotonic()
    fps = 0.0
    detections = []

    annotate_video = rec_cfg.get("annotate", True)
    status = ""
    last_activity = time.time()                 # last time any vehicle was in view
    next_background = time.time() + (background_every or 0)

    try:
        while not stop["flag"]:
            frame = camera.read()

            # 1) detection + tracking on every n-th frame
            if frame.index % every_n == 0:
                detections = detector.track(frame.color)
                if detections:
                    last_activity = frame.ts
                for event in builder.update(frame.ts, detections, frame.depth_m):
                    db.add_vehicle_event(event)
                    if audio is not None:
                        audio.request_event_clip(event.t_pass, event.vehicle_class,
                                                 event.event_uuid)
                    n_events += 1
                    log.info("Vehicle: %-8s #%-4d speed=%s km/h  closest=%s m  %s",
                             event.vehicle_class, event.track_id,
                             "?" if event.speed_kmh is None else f"{event.speed_kmh:.0f}",
                             "?" if event.min_distance_m is None else f"{event.min_distance_m:.1f}",
                             event.direction)
                n_processed += 1

                # a "background" clip now and then, when no vehicle is around
                if (audio is not None and background_every and frame.ts >= next_background
                        and not builder.active and frame.ts - last_activity > 4.0):
                    audio.request_background_clip(frame.ts)
                    next_background = frame.ts + background_every

                elapsed = time.monotonic() - t_stats
                if elapsed >= 10:
                    fps = n_processed / elapsed
                    skipped = ", ".join(f"{k} {v}" for k, v in builder.dropped.items()) or "none"
                    log.info("%.1f fps | active tracks %d | events %d | not counted: %s | "
                             "DB %s, %d queued | %s", fps, len(builder.active), n_events,
                             skipped, "online" if db.online() else "offline", db.pending(),
                             audio.status() if audio is not None else "audio off")
                    n_processed, t_stats = 0, time.monotonic()
                    db.add_system_status(frame.ts, fps, len(builder.active), n_events,
                                         audio.state if audio is not None else None)
                status = ((f"{fps:.1f}" if fps else "--") + f" det fps | counted {n_events} | "
                          f"DB {'online' if db.online() else 'offline'}"
                          + (f" | {audio.status()}" if audio is not None else ""))

            # 2) video / live window, with the latest boxes drawn on every frame
            if recorder is not None or args.show:
                vis = annotate(frame.color, detections, frame.ts, builder.line_u,
                               builder.counted_ids(), status)
                if recorder is not None:
                    recorder.write(frame.ts, vis if annotate_video else frame.color)
                if args.show:
                    import cv2
                    cv2.imshow("noise monitor", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        log.info("Shutting down...")
        for event in builder.flush():
            db.add_vehicle_event(event)
            if audio is not None:
                audio.request_event_clip(event.t_pass, event.vehicle_class, event.event_uuid)
            n_events += 1
        if audio is not None:
            audio.stop()
        db.end_session()
        db.close()
        if recorder is not None:
            recorder.close()
        camera.stop()
        if args.show:
            import cv2
            cv2.destroyAllWindows()
        log.info("Done. %d vehicle events this session. Not counted: %s", n_events,
                 dict(builder.dropped) or "none")


if __name__ == "__main__":
    main()
