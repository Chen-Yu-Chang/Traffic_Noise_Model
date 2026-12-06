# Low-Cost, Vehicle-Level Traffic Noise Monitoring

**A roadside node that hears which vehicles make a street loud.** A depth camera and a cheap MEMS
microphone record the same street on one clock. The camera detects and tracks every vehicle, and its labels
train a sound model that tells buses from cars **from audio alone**.

*Chen-Yu Chang and Victor Liu · Carnegie Mellon University · 12-778 Sensors, Data, and Models in Engineering Systems (Fall 2026)*

| 1,113 | AUC 0.86 | +6 dB |
|:---:|:---:|:---:|
| vehicles labelled in two sessions (108 min) | bus vs car from audio alone, on held-out audio | a bus vs a car in the same lane |

---

## Why

City traffic noise is not shared evenly. A few busy corridors carry most of the buses and trucks, and the
people who live there pay for it. Cities rarely know which streets are loud, when, or which vehicles cause it.
This project tests whether a low-cost roadside microphone can answer that, vehicle by vehicle, so a network of
nodes could give planners a street-by-street noise report.

## How it works

```
 STREET
   │
   ├─ RealSense D455 ──► Jetson Orin NX: YOLO11n (TensorRT) ──► ByteTrack ──► one "vehicle event" per vehicle
   │   (RGB + depth)                                                           (class, t_pass, speed, distance)
   │                                                                                  │
   └─ INMP441 mic ─I²S─► ESP32 ─USB (AUD1 frames)─► Jetson: clock sync ──► dB(A) every 125 ms
                                                                     └──► 5 s audio clip per vehicle
                                                                                  │
                      SQLite outbox on the Jetson (never loses data) ──► PostgreSQL on the laptop ──► Grafana
                                                                                  │
                                            Analysis: camera labels + audio clips ──► bus-vs-car sound model
```

**The camera teaches the microphone.** Every vehicle event and its audio clip share a UUID (`event_uuid`),
so each pass becomes a labelled training example without hand labelling.

### 1 · Sensing

| Part | Role |
|---|---|
| Intel RealSense D455 | RGB + depth, 848×480 at 30 fps (must be on USB 3) |
| reComputer J4011 (Jetson Orin NX 8 GB, JetPack 6.2) | YOLO11n as a TensorRT FP16 engine + ByteTrack, ~15 fps |
| INMP441 MEMS microphone + ESP32 | 24-bit, 16 kHz audio, sent over USB in framed packets with a sample counter and CRC |

- **Vehicle events:** a vehicle is counted when its tracked box crosses the counting line in the image centre
  (`t_pass`). Depth gives its distance and speed; stationary or half-seen objects are skipped.
- **Audio sync:** the ESP32 has its own clock. The Jetson fits *sample counter vs. arrival time* to get the
  real sample rate and maps every sample onto the camera clock. Lost samples are filled with silence, so time
  never drifts. Clap tests show sound and video line up within milliseconds.
- **Levels:** A-weighted level (LAeq) every 125 ms, plus a 5 s clip around every vehicle and the continuous WAV.

### 2 · Data

**Database:** a SQLite outbox on the Jetson, synced to PostgreSQL on a laptop (Docker). Rows carry UUIDs, so a
re-sent row after a Wi-Fi drop is never duplicated.

| Table | One row per |
|---|---|
| `sessions` | recording session |
| `vehicle_events` | vehicle: class, `t_enter` / `t_pass` / `t_exit`, speed, distance, direction, manual `label_override` |
| `audio_levels` | 125 ms dB(A) reading |
| `audio_clips` | 5 s WAV around a vehicle (linked by `event_uuid`) |
| `acoustic_predictions` | sound-model output for a clip |
| `system_status` | health every 10 s (fps, mic sample rate, lost samples) |

Views join the two sensors, for example `vehicle_noise` (each vehicle with its peak dB(A)),
`isolated_vehicle_events` (no other vehicle within ±3 s), `minute_dataset` (traffic + noise per minute,
averaged as energy) and `training_clips`.

**Dashboard:** Grafana, live every 5 s: sound level with vehicle markers, vehicles per minute by type,
loudness by type, unusually loud vehicles and system health.

**Field data:** Forbes Ave, Pittsburgh, two evenings (24 Nov and 1 Dec 2026), 108 min, 1,035 cars, 72 buses,
6 trucks. Camera labels were audited against the video (SUVs, pickups and vans count as car; shuttles as bus).
**Split:** chronological, trained on the first part of each recording (79 min) and tested once on the last part
(29 min: 21 buses, 222 cars). Model settings were chosen with time-block validation inside the training part.

### 3 · Modeling

| Task | Method | Pipeline |
|---|---|---|
| Bus vs car | Spectral | 3 s around the pass → 48 mel bands (50–8000 Hz), shape only → StandardScaler → PCA(16) → logistic regression |
| | Spectral + level | the same + 4 level features (peak, peak − median, duration, centre level) |
| | PANNs + classifier | embeddings of an AudioSet-pretrained CNN → logistic regression on our labels |
| Noise by type | Pass-by level | loudest moment of each pass, relative to the median car of the same day |

## Results

**A · Vehicle classification (test set, 21 buses / 222 cars)**

- All three methods reach **AUC 0.86**: the simple 48-band model matches the large pretrained network and runs live on the Jetson.
- Spectral + level: **19 of 21 buses found**, 58 of 222 cars flagged at the chosen threshold.
- Trained on one day and tested on the other: **0.90 and 0.82**.

**B · Who is the noise source?**

- 20 of 21 test buses were louder than the median car.
- Median bus 9 dB (day 1) and 7 dB (day 2) louder than the median car.
- Same lane, all data: **+6.5 dB** (near lane) and **+6.1 dB** (far lane), about 4× the sound energy.

**Also tested:** trucks are not detectable yet (only 6; AUC 0.54). Counting vehicles from audio follows the
trend only (r = 0.62 per 30 s). Audio-only streaming without the camera is preliminary: 12 to 19 of 21 buses
raised an alarm, with 0.5 to 1.3 false alarms per minute.

## Repository layout

```
noise_monitor/        Jetson program: camera, YOLO + tracking, events, AUD1 audio, levels, clips, database sync
esp32/                ESP32 firmware (esp32_mic_framed.ino): INMP441 → framed AUD1 stream over USB
db/                   schema.sql, docker-compose (PostgreSQL 16 + Grafana 11), Grafana provisioning + dashboard
scripts/              camera/mic tests, mic calibration, A/V clap sync test, TensorRT export, CSV export
tests/                automated tests (events, database, audio pipeline, dashboard queries)
analysis_v2/          final analysis, steps 1–7 (labels, bus vs car, noise source, trucks, counting, streaming) + report
analysis/             first analysis of session 1 (earlier version, kept for reference)
demo/                 "Bus or car?" live demo (web page, live mic on the Jetson or offline from clips)
nm                    one-word commands on the Jetson (check, start, stop, status, log, …)
laptop.sh             the same from the laptop over SSH, plus database, dashboard, deploy and pull
config.default.yaml   all settings with defaults (your changes go in config.yaml)
```

## Quick start

**Requirements:** Jetson with JetPack 6, the Jetson build of PyTorch, D455, ESP32 + INMP441, and a laptop
with Docker Desktop.

### Jetson (once)

```bash
# Install the Jetson PyTorch wheel first (https://docs.ultralytics.com/guides/nvidia-jetson/), then:
python3 -m venv --system-site-packages ~/noise-env && source ~/noise-env/bin/activate
pip install -r requirements.txt
sudo apt install python3-libnvinfer tmux ffmpeg
sudo usermod -aG dialout $USER            # serial port access (log in again)
./nm build-engine                         # TensorRT YOLO engine, a few minutes
./nm tests && ./nm check
```

Protect the Jetson PyTorch from being replaced by a PC build:

```bash
pip freeze | grep -E "^(torch|torchvision)==" > ~/jetson-constraints.txt
echo 'export PIP_CONSTRAINT=~/jetson-constraints.txt YOLO_AUTOINSTALL=false' >> ~/.bashrc
```

Flash `esp32/esp32_mic_framed/esp32_mic_framed.ino` with the Arduino IDE (ESP32 core 3.x; SCK 26, WS 25, SD 33).

### Laptop

```bash
./laptop.sh setup          # Jetson SSH address + password-free login
./laptop.sh deploy         # copy the code to the Jetson (keeps its settings and data)
./laptop.sh db-up          # PostgreSQL + Grafana (http://localhost:3000)
./laptop.sh connect-db     # point the Jetson at this laptop's database
```

### Each recording session

```bash
./laptop.sh check                       # GPU, camera on USB 3, ESP32, database, disk
./laptop.sh start "Forbes Ave, evening"
./laptop.sh dashboard                   # live view
./laptop.sh status
./laptop.sh stop
./laptop.sh pull all                    # CSVs, clips, logs, video and audio into results/
```

Settings: `./laptop.sh nm set <key> <value>`, for example `recording.video true`. Microphone tools:
`./laptop.sh nm test-audio`, `nm check-mic`, `nm av-sync` (clap test) and `nm calibrate` (reference meter).

### Analysis

```bash
cd analysis_v2
pip install -r requirements.txt
python run_all.py          # steps 1–7 → <step>/out/, report → report/out/ (REPORT_full, POSTER_data, EVIDENCE)
```

Expects the field audio in `data/audio/` and the reviewed labels in `analysis_v2/labels/`.

### Live demo: "Bus or car?"

```bash
demo/laptop_demo.sh offline     # no hardware: quiz clips play in the browser
demo/laptop_demo.sh live        # Jetson + mic: a speaker plays the clip into the microphone
```

The page (http://localhost:8050) plays held-out test clips, shows the live bus score, and reveals the
camera's label. It uses the shape-only model (48 bands, test AUC 0.87), which ignores loudness, so speaker
volume does not matter. Rebuild the model and clips with
`python demo/prepare_demo.py --analysis analysis_v2`.

## Limitations and next steps

- One site, two evenings. The microphone is not calibrated, so levels are relative (differences between vehicles are valid).
- Only 6 trucks: not detectable yet. Record at delivery hours.
- The far lane (~14 m) is heard much more weakly than the near lane.
- Next: more sites and seasons, a microphone mounted closer to the traffic, calibration against a sound level
  meter, and live audio-only operation, so nodes could be deployed across a city without cameras.

## Acknowledgements

YOLO11 and ByteTrack via [Ultralytics](https://github.com/ultralytics/ultralytics),
[PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) pretrained on AudioSet,
Intel RealSense SDK, PostgreSQL and Grafana.
