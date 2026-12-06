-- =====================================================================
-- Street Noise Monitor - PostgreSQL schema (runs on the Host PC)
--
--   sessions             one row per recording session at the roadside
--   vehicle_events       one row per vehicle the camera saw pass   (Jetson)
--   audio_levels         dB level ~8 times per second              (ESP32 -> Jetson)
--   audio_clips          short audio files cut around each event   (training data)
--   acoustic_predictions what the sound-only model guessed for a clip
--
-- All times are TIMESTAMPTZ (stored in UTC). Rows are identified by UUIDs
-- created on the Jetson, so re-sending a row after a network drop never
-- creates a duplicate.
-- Safe to run more than once.
-- =====================================================================

CREATE TABLE IF NOT EXISTS sessions (
    session_id     UUID PRIMARY KEY,
    started_at     TIMESTAMPTZ NOT NULL,
    ended_at       TIMESTAMPTZ,
    mode           TEXT NOT NULL CHECK (mode IN ('collect', 'predict')),
    location_name  TEXT,
    latitude       DOUBLE PRECISION,
    longitude      DOUBLE PRECISION,
    notes          TEXT
);

-- Labels used across tables. 'shuttle' and 'scooter' are for manual labels,
-- since the stock YOLO model cannot tell a shuttle from a transit bus.
CREATE TABLE IF NOT EXISTS vehicle_classes (
    name TEXT PRIMARY KEY
);
INSERT INTO vehicle_classes (name) VALUES
    ('car'), ('bus'), ('shuttle'), ('truck'), ('motorcycle'),
    ('bicycle'), ('scooter'), ('background')
ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS vehicle_events (
    event_id          BIGSERIAL PRIMARY KEY,
    event_uuid        UUID NOT NULL UNIQUE,
    session_id        UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    track_id          INTEGER NOT NULL,
    vehicle_class     TEXT NOT NULL REFERENCES vehicle_classes(name),
    class_confidence  REAL,
    t_enter           TIMESTAMPTZ NOT NULL,
    t_pass            TIMESTAMPTZ NOT NULL,   -- closest approach to the camera
    t_exit            TIMESTAMPTZ NOT NULL,
    min_distance_m    REAL,
    speed_kmh         REAL,
    direction         TEXT CHECK (direction IN ('left_to_right', 'right_to_left', 'unknown')),
    n_frames          INTEGER NOT NULL,
    label_override    TEXT REFERENCES vehicle_classes(name),  -- manual fix, e.g. 'shuttle'
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (t_enter <= t_pass AND t_pass <= t_exit)
);
CREATE INDEX IF NOT EXISTS vehicle_events_session_time ON vehicle_events (session_id, t_pass);

CREATE TABLE IF NOT EXISTS audio_levels (
    session_id  UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    ts          TIMESTAMPTZ NOT NULL,
    laeq_db     REAL NOT NULL,     -- A-weighted level over 125 ms ("fast")
    lzeq_db     REAL,              -- unweighted level, optional
    PRIMARY KEY (session_id, ts)
);

CREATE TABLE IF NOT EXISTS audio_clips (
    clip_id       BIGSERIAL PRIMARY KEY,
    clip_uuid     UUID NOT NULL UNIQUE,
    session_id    UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    event_uuid    UUID REFERENCES vehicle_events(event_uuid) ON DELETE SET NULL,
    t_start       TIMESTAMPTZ NOT NULL,
    t_end         TIMESTAMPTZ NOT NULL,
    file_path     TEXT NOT NULL,
    sample_rate   INTEGER NOT NULL,
    peak_laeq_db  REAL,
    label         TEXT REFERENCES vehicle_classes(name),
    label_source  TEXT CHECK (label_source IN ('camera', 'manual')),
    split         TEXT CHECK (split IN ('train', 'val', 'test')),
    CHECK (t_start < t_end)
);
CREATE INDEX IF NOT EXISTS audio_clips_session_time ON audio_clips (session_id, t_start);

CREATE TABLE IF NOT EXISTS acoustic_predictions (
    pred_id          BIGSERIAL PRIMARY KEY,
    clip_uuid        UUID NOT NULL REFERENCES audio_clips(clip_uuid) ON DELETE CASCADE,
    model_version    TEXT NOT NULL,
    predicted_class  TEXT NOT NULL REFERENCES vehicle_classes(name),
    confidence       REAL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (clip_uuid, model_version)
);

-- ---------------------------------------------------------------------
-- Views (ready-made queries)
-- ---------------------------------------------------------------------

-- The label to use: the manual correction if someone set one.
CREATE OR REPLACE VIEW vehicle_events_labeled AS
SELECT e.*, COALESCE(e.label_override, e.vehicle_class) AS final_class
FROM vehicle_events e;

-- "Clean" events: no other motor vehicle passed within 3 seconds.
-- These are the safest clips to use as training data for the sound model.
-- (Bicycles are ignored here because they are almost silent.)
CREATE OR REPLACE VIEW isolated_vehicle_events AS
SELECT e.*
FROM vehicle_events_labeled e
WHERE NOT EXISTS (
    SELECT 1
    FROM vehicle_events_labeled o
    WHERE o.session_id = e.session_id
      AND o.event_uuid <> e.event_uuid
      AND o.final_class NOT IN ('bicycle', 'scooter')
      AND o.t_pass BETWEEN e.t_pass - INTERVAL '3 seconds'
                       AND e.t_pass + INTERVAL '3 seconds'
);

-- Traffic per minute (inputs for the regression baseline).
CREATE OR REPLACE VIEW traffic_per_minute AS
SELECT session_id,
       date_trunc('minute', t_pass)                               AS minute,
       count(*) FILTER (WHERE final_class = 'car')                AS cars,
       count(*) FILTER (WHERE final_class IN ('bus', 'shuttle'))  AS buses,
       count(*) FILTER (WHERE final_class = 'truck')              AS trucks,
       count(*) FILTER (WHERE final_class IN ('bicycle', 'scooter')) AS bikes,
       avg(speed_kmh)                                             AS mean_speed_kmh
FROM vehicle_events_labeled
GROUP BY 1, 2;

-- Noise per minute. Decibels are logarithmic, so they must be averaged as
-- ENERGY (convert to power, average, convert back), never as plain numbers.
CREATE OR REPLACE VIEW noise_per_minute AS
SELECT session_id,
       date_trunc('minute', ts)                         AS minute,
       10 * log(avg(power(10, laeq_db / 10.0)))         AS leq_db,
       max(laeq_db)                                     AS lmax_db,
       count(*)                                         AS n_samples
FROM audio_levels
GROUP BY 1, 2;

-- One row per minute with both traffic and noise: the regression table.
CREATE OR REPLACE VIEW minute_dataset AS
SELECT n.session_id, n.minute, n.leq_db, n.lmax_db,
       COALESCE(t.cars, 0)   AS cars,
       COALESCE(t.buses, 0)  AS buses,
       COALESCE(t.trucks, 0) AS trucks,
       COALESCE(t.bikes, 0)  AS bikes,
       t.mean_speed_kmh
FROM noise_per_minute n
LEFT JOIN traffic_per_minute t USING (session_id, minute);

-- ---------------------------------------------------------------------
-- Sound + vehicles together
-- ---------------------------------------------------------------------

-- One row per vehicle with the noise it made: the loudest 125 ms level and
-- the energy-average level within +-2 s of the moment it passed.
-- This is the per-vehicle table for the regression (noise vs. class/speed).
CREATE OR REPLACE VIEW vehicle_noise AS
SELECT e.event_uuid, e.session_id, e.final_class, e.t_pass, e.speed_kmh,
       e.min_distance_m, e.direction,
       max(a.laeq_db)                                   AS peak_laeq_db,
       10 * log(avg(power(10, a.laeq_db / 10.0)))       AS leq_4s_db,
       count(a.ts)                                      AS n_levels
FROM vehicle_events_labeled e
JOIN audio_levels a
  ON a.session_id = e.session_id
 AND a.ts BETWEEN e.t_pass - INTERVAL '2 seconds' AND e.t_pass + INTERVAL '2 seconds'
GROUP BY e.event_uuid, e.session_id, e.final_class, e.t_pass, e.speed_kmh,
         e.min_distance_m, e.direction;

-- Audio clips ready for training the sound model.
--   train_label: the camera's label, or your manual label_override if you set one
--   clean:       vehicle clips -> no other vehicle within 3 s (isolated_vehicle_events)
--                background clips -> no counted vehicle anywhere inside the clip
CREATE OR REPLACE VIEW training_clips AS
SELECT c.clip_uuid, c.session_id, c.file_path, c.t_start, c.t_end, c.peak_laeq_db, c.split,
       COALESCE(e.final_class, c.label) AS train_label,
       CASE WHEN c.event_uuid IS NOT NULL THEN
                EXISTS (SELECT 1 FROM isolated_vehicle_events i
                        WHERE i.event_uuid = c.event_uuid)
            ELSE
                NOT EXISTS (SELECT 1 FROM vehicle_events o
                            WHERE o.session_id = c.session_id
                              AND o.t_exit >= c.t_start AND o.t_enter <= c.t_end)
       END AS clean
FROM audio_clips c
LEFT JOIN vehicle_events_labeled e ON e.event_uuid = c.event_uuid;

-- ---------------------------------------------------------------------
-- System health, one row every 10 s while recording (for the dashboard)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS system_status (
    session_id          UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    ts                  TIMESTAMPTZ NOT NULL,
    det_fps             REAL,          -- YOLO frames per second
    active_tracks       INTEGER,
    events_total        INTEGER,       -- vehicles counted so far this session
    audio_connected     BOOLEAN,       -- NULL = microphone disabled
    audio_fs_hz         REAL,          -- measured ESP32 sample rate
    audio_laeq_db       REAL,
    audio_lost_samples  BIGINT,        -- cumulative this session: lost on the USB link
    audio_esp_lost      BIGINT,        -- cumulative: lost inside the ESP32 (estimate)
    audio_crc_errors    INTEGER,
    audio_reboots       INTEGER,
    db_queue            INTEGER,       -- rows waiting on the Jetson to be uploaded
    PRIMARY KEY (session_id, ts)
);
