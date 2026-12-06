# Changelog

All changes to the Jetson vision node and the database are recorded here.
Newest version at the top.

**How to add an entry:** copy the template at the bottom into the top of the list. Give it the next version number, today's date and your name, then list what changed under Added / Changed / Fixed / Removed. Also update `__version__` in `noise_monitor/__init__.py`.

Version numbers follow `MAJOR.MINOR.PATCH`:
- **PATCH** (0.1.0 → 0.1.1): bug fix or small change, nothing else needs to change.
- **MINOR** (0.1.x → 0.2.0): new feature, or a change to `config.yaml` or the database schema.
- **MAJOR**: a big redesign that breaks old data or configs.

> ⚠️ If an entry touches **`db/schema.sql`** or **`config.yaml`**, say so clearly. The other person needs to update their database or their config file.

---

## [0.5.0] - 2026-11-24 - Enzo (+ teammate's audio work)

**Camera + microphone now run as one program**, write to one database, and show on one dashboard.
Built on the teammate's ESP32 firmware and audio tools (AUD1 frames, separate audio process, clock fit).

### Added
- ESP32 firmware `esp32/esp32_mic_framed/esp32_mic_framed.ino` (teammate): AUD1 frames
  (counter, ESP32 clock, CRC-16). Replaces the 0.3.0 sketch, which was never flashed.
- `noise_monitor/aud1.py`: AUD1 parser and safe port opening, taken from the teammate's
  `receive_audio.py` / `av_sync_test.py`, shared by the main program and the tools.
- `audio.py` rewritten around AUD1:
  - runs in its **own process** (as a thread it was starved by the camera loop; teammate's finding)
  - clock = line fit of sample counter vs. arrival time (real sample rate) + lower envelope
    (removes USB jitter). This is the same method as `av_sync_test.py`; on the recorded clap tests
    it agrees within 4 ms
  - new setting `audio.sync_offset_ms` (same sign as `av_sync_test.py --audio-offset-ms`)
  - lost samples are filled with silence; CRC errors, ESP32-side loss and reboots are reported
  - WAV `.csv` now has one row per frame (ESP32 counter, ESP32 clock, arrival time, fitted time)
- Table `system_status` + 4 dashboard panels: YOLO fps, measured mic sample rate,
  mic samples lost, rows waiting to upload.
- Teammate tools included in `scripts/`: `receive_audio.py`, `check_mic.py`, `av_sync_test.py`.
  New `./nm` commands: `check-mic`, `av-sync`, `replay-audio`, `migrate-config`.
- `scripts/replay_audio.py`: runs a recorded av-sync folder through the real pipeline.
- `./nm migrate-config` (also run automatically by `./laptop.sh deploy`): shrinks an old full
  `config.yaml` to just your own changes, so new defaults apply (a backup is kept).
- Tests (33 pass): AUD1 framing, CRC, gaps, reboots, clock with a fast ESP32 + jitter,
  sync offset, lost frames, the audio process with a fake ESP32, and a **real 6.5 s ESP32
  recording** whose claps must land in the right 125 ms blocks.
  Checked end to end with a fake camera + fake AUD1 ESP32: the loudest audio block lands within
  ±70 ms of each vehicle's `t_pass` in PostgreSQL.

### Changed
- `test_audio.py`, `calibrate_mic.py` use AUD1.
- `./nm check` warns if the ESP32 is busy in another program, or if config.yaml is the old format.
- `requirements.txt`: teammate's pins (`numpy>=2.0,<2.3`, `scipy>=1.13,<1.16`, `pyserial>=3.5`).

**Schema changed:** yes. New table `system_status`. Run `./laptop.sh db-schema` (safe to re-run).
**Config changed:** yes. New `audio.sync_offset_ms`. Old full configs are migrated automatically on deploy.
**ESP32:** flash `esp32_mic_framed.ino` (if it isn't already on the board).
**Tested on:** tests + simulated hardware + the teammate's real recordings. Not yet live on the Jetson.

---

## [0.4.0] - 2026-11-19 - Enzo

Live dashboard + one-word commands.

### Added
- **Grafana dashboard** "Street Noise Monitor" (`db/grafana/`), loaded automatically by
  `docker compose` and opened as the home page at http://localhost:3000. It refreshes every 5 s.
  14 panels: live/average dB(A), vehicle counts, heavy vehicles, unusually loud vehicles
  (threshold selector), data age, a dB(A) chart with vehicle marks, vehicles per minute by type,
  totals and average peak loudness per type, latest vehicles, loud vehicles table, training
  clips, sessions. Anyone on the network can view it without logging in.
- **`./nm`** (Jetson): `check`, `start "notes"` (background in tmux, survives SSH logout, logs to
  `data/logs/`), `stop`, `status`, `log`, `test-camera`, `test-audio`, `calibrate`, `set`/`get`,
  `export`, `build-engine`, `tests`.
- **`./laptop.sh`** (laptop): `setup` (password-free SSH), `db-up`/`db-down`/`db-schema`/`db-sql`/
  `db-reset`, `dashboard`, `connect-db` (finds the laptop's IP and configures the Jetson),
  `deploy`, `pull [all]`, `ssh`, and remote `check`/`start`/`stop`/`status`/`log`/`nm …`.
- **Settings split:** `config.default.yaml` (all defaults, replaced by updates) +
  `config.yaml` (only your changes, never overwritten by `deploy`). `./nm set key value` edits it.
  `./nm calibrate` can save the new offset itself.
- Tests: dashboard structure, and every dashboard query run against PostgreSQL with Grafana's exact
  macro expansion (31 tests pass). `./nm` and `./laptop.sh` were tested end to end against a
  simulated Jetson over SSH.

### Changed
- `docker-compose.yml`: Grafana pinned to 11.3.0, database health check, passwords from `db/.env`.
- Database sync: a row that PostgreSQL refuses (e.g. an unknown label) is now set aside with its
  error instead of blocking every row behind it. `./nm status` shows how many.
- `main.py`: waits up to 6 s for the microphone before counting vehicles, so the first vehicle
  gets an audio clip too.
- Clearer message when a clip can't be cut (before the mic started vs. too old).

**Schema changed:** no (views from 0.3.0 still apply). **Config changed:** yes. `config.yaml` is now
only your overrides. An old full `config.yaml` still works, but you can shrink it (see `config.example.yaml`).
**Tested on:** simulated hardware only. Grafana itself was not started here (its image couldn't be
downloaded in the test environment); the queries and provisioning format were checked against Grafana 11.3.0's source.

---

## [0.3.0] - 2026-11-19 - Enzo

Microphone added: ESP32 audio over USB is now stored with the vehicle data, on the same clock.

### Added
- **ESP32 sketch** `esp32/noise_mic_stream/noise_mic_stream.ino`: sends INMP441 audio
  (16 kHz, 24-bit) as binary packets with a counter and checksum over USB (921600 baud).
  Replaces printing samples as text.
- **`noise_monitor/audio.py`**, running in its own thread:
  - reads and checks the packets, detects lost packets, and survives the ESP32 being unplugged or reset
  - timestamps every sample on the Jetson clock (same as the camera), filtering out USB delay
  - computes dB(A) and unweighted dB every 125 ms (IEC A-weighting filter, calibration offset)
  - collect mode: continuous `.wav` recording (24-bit) + a `.csv` mapping sample → time
  - collect mode: a 5 s clip around each vehicle's `t_pass`, plus a "background" clip
    at most once a minute when no vehicle is in view
- `Database.add_audio_clip()`. The audio fills the existing `audio_levels` and `audio_clips` tables.
- Views `vehicle_noise` (peak and average dB(A) per vehicle) and `training_clips`
  (clips with final label + `clean` flag).
- `scripts/test_audio.py` (live dB meter / link check) and `scripts/calibrate_mic.py`
  (calibrate against a reference meter).
- Audio level and packet loss shown in the status log and on the video.
- Tests: packet parsing with junk/corruption, dB accuracy (94 dB reference tone, A-weighting at
  100 Hz), clock with random USB delay, lost packets, clip cutting, a fake ESP32 on a virtual
  serial port, and the new PostgreSQL views (28 tests pass). Full main loop checked with a fake
  camera + fake ESP32.

### Changed
- `main.py`: starts the audio thread, requests a clip for every vehicle event, and waits up to 3.5 s
  at shutdown so the last vehicle's clip is complete.
- `requirements.txt`: added `scipy`, `pyserial`.

**Schema changed:** yes. Only new views were added (no table changes); re-run
`psql -U noise -d noise -f db/schema.sql` on the Host PC.
**Config changed:** yes. New `audio:` section (copy it into your `config.yaml`).
**ESP32 firmware changed:** yes. Flash the new sketch (keep your pin numbers).
**Tested on:** unit tests + simulated ESP32. Not yet on the real ESP32/Jetson.

---

## [0.2.0] - 2026-11-10 - Enzo

Changes based on the first indoor screen test (traffic video on a monitor, 32 events in about 40 s).

### Added
- **Annotated video** (`annotate.py`, `recording.annotate: true`): boxes, track ID, class and
  confidence, the counting line, `COUNTED` once a vehicle crosses it, and a UTC + local clock.
  Also used by `--show`.
- **Counting line** (`events.count_line_x`, `require_line_crossing`): a vehicle is saved only if
  its box center crosses the line (default: image center).
- **Stationary filter** (`events.min_travel_fraction`): tracks that move less than 15% of the
  image width (parked cars, objects at the edge) are not saved.
- Status log and shutdown message show how many tracks were skipped and why
  (`too_short`, `stationary`, `no_line_crossing`).
- Tests for the counting line, parked cars, a vehicle hidden for 1.5 s, and annotation (17 tests pass).

### Changed
- **`t_pass` = time the vehicle crosses the counting line**, interpolated between frames.
  Before, it was the frame with the smallest depth, which is noisy. With the camera facing
  straight across the road, both are the same moment.
- `events.track_timeout_s` 1.0 → **2.5 s**. In the test, track IDs 60 and 64 were each saved
  twice: the tracker keeps a lost vehicle for about 2 s, but we closed it after 1 s.
- `recording.video_scale` 0.5 → **1.0**, so labels are readable (about 1–2 GB/hour).
- `main.py`: detection now runs before the frame is written, so the video shows the current boxes.

**Schema changed:** no.
**Config changed:** yes. New keys `events.count_line_x`, `events.require_line_crossing`,
`events.min_travel_fraction`, `recording.annotate`; changed `events.track_timeout_s`,
`recording.video_scale`. Copy these into your own `config.yaml` (keep your own database/site settings).
**Tested on:** unit tests only. Not yet on the Jetson.

---

## [0.1.4] - 2026-11-10 - Enzo

### Fixed
- Crash on start: `RuntimeError: The NVIDIA driver on your system is too old (found version 12060)`.
  Cause: TensorRT's Python package wasn't visible in the venv, so Ultralytics auto-installed
  `tensorrt-cu12` and NVIDIA CUDA libraries from PyPI. Those need a newer driver than
  JetPack 6.2 (CUDA 12.6) has.

### Changed
- `detector.py`, `scripts/export_tensorrt.py`: set `YOLO_AUTOINSTALL=false` so Ultralytics can
  no longer pip-install packages on its own.
- `scripts/export_tensorrt.py`: stops with a clear message if JetPack's TensorRT Python package
  is missing, instead of letting a PyPI version be installed.

**Schema changed:** no. **Config changed:** no.
- `README.md`: new "Protect the Jetson PyTorch" step. It pins torch/torchvision with a pip constraints file so later installs can't replace them with a CUDA 13 PyPI build.

**Setup changed:** yes. Reinstall the Jetson PyTorch wheels if `torch.version.cuda` isn't 12.6, then remove the PyPI `tensorrt*` / `nvidia-*` packages, install
`python3-libnvinfer`, and rebuild the engine (see README / chat steps).

---

## [0.1.3] - 2026-11-05 - Enzo

### Fixed
- `scripts/test_camera.py`: the "Average fps" line counted the time spent shutting the camera
  down, so it showed ~25 fps when the camera was really running at 30 fps.

**Schema changed:** no. **Config changed:** no.
**Tested on:** Jetson. Camera confirmed at 30 fps (33 ms frame gap) on USB 3.

---

## [0.1.2] - 2026-11-05 - Enzo

### Added
- `scripts/list_camera_modes.py`: prints the camera's USB link speed (2.x vs 3.x), firmware
  version, and every color/depth mode it supports. Use it when the camera won't start.

### Changed
- `scripts/test_camera.py`: new `--width`, `--height`, `--fps` options, and a clear message
  pointing to `list_camera_modes.py` when the camera fails with "Couldn't resolve requests".

**Schema changed:** no. **Config changed:** no.
**Tested on:** not yet on the Jetson.

---

## [0.1.1] - 2026-10-22 - Enzo

### Added
- `detector.py`: at startup, checks whether CUDA (the GPU) is available and logs either
  `CUDA OK: running YOLO on GPU (...)` or a warning that YOLO is running on the CPU.

### Changed
- `detector.py`: YOLO is now told explicitly which device to use (`device=0` for the GPU,
  `"cpu"` otherwise). Before, it chose on its own, so a wrong PyTorch install could make
  YOLO silently run about 10× slower on the CPU.

**Schema changed:** no. **Config changed:** no.

---

## [0.1.0] - 2026-10-22 - Enzo

First version of the Jetson processing node and the output database.

### Added
- **Camera (`camera.py`):** Intel RealSense D455 capture at 848×480, 30 fps. Color and depth
  (in meters) are aligned pixel-by-pixel, and every frame gets a UTC timestamp on the Jetson's clock.
- **Detection (`detector.py`):** YOLO11n (Ultralytics) with ByteTrack tracking for car, bus,
  truck, bicycle and motorcycle. Uses the TensorRT engine if present, otherwise the `.pt` model.
- **Vehicle events (`events.py`):** one record per passing vehicle with class (majority vote),
  `t_enter` / `t_pass` (closest approach) / `t_exit`, closest distance, speed in km/h (line fit
  of 3D positions over time), and direction.
- **Storage (`database.py`):** a local SQLite outbox on the Jetson plus a background sync to
  PostgreSQL on the Host PC. Data is kept if the network drops, and rows are never duplicated
  (UUIDs + `ON CONFLICT`).
- **Database schema (`db/schema.sql`):** tables `sessions`, `vehicle_classes`, `vehicle_events`,
  `audio_levels`, `audio_clips`, `acoustic_predictions`. Views `vehicle_events_labeled`,
  `isolated_vehicle_events`, `traffic_per_minute`, `noise_per_minute` (energy-averaged dB),
  `minute_dataset`.
- **Host PC setup (`db/docker-compose.yml`):** PostgreSQL 16 + Grafana.
- **Video recording (`recorder.py`, optional):** mp4 segments, each with a CSV of exact frame timestamps.
- **Main loop (`main.py`):** `--mode collect|predict`, `--show`, `--notes`, clean shutdown on Ctrl+C.
- **Scripts:** `test_camera.py`, `export_tensorrt.py`, `export_local_csv.py`.
- **Tests:** event logic with simulated vehicles, outbox, and sync to a real PostgreSQL
  (including a simulated network outage).
- `README.md` with setup steps and `config.yaml` with all settings.

---

<!-- TEMPLATE: copy this block to the top of the list

## [0.x.y] - YYYY-MM-DD - Your name

### Added
- 

### Changed
- 

### Fixed
- 

### Removed
- 

**Schema changed:** yes/no (what to run).  **Config changed:** yes/no (which keys).
**Tested on:** Jetson / laptop / not tested.

-->
