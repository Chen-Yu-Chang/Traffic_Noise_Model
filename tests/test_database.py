"""Database tests.

The outbox tests always run. The PostgreSQL test runs only when PG_TEST_DSN is
set, e.g.
    PG_TEST_DSN=postgresql://noise:noise@localhost:5432/noise python -m pytest tests -q
"""

import os
import time

import pytest

from noise_monitor.database import Database, LocalOutbox, build_insert
from noise_monitor.events import VehicleEvent


def make_event(t0=1_700_000_000.0, cls="car"):
    import uuid
    return VehicleEvent(str(uuid.uuid4()), 7, cls, 0.81, t0, t0 + 1, t0 + 2, 9.5, 31.2,
                        "left_to_right", 30)


def test_outbox_roundtrip(tmp_path):
    ob = LocalOutbox(str(tmp_path / "x.db"))
    ob.enqueue("audio_levels", {"session_id": "s", "ts": "2026-01-01T00:00:00+00:00",
                                "laeq_db": 61.2})
    assert ob.count_pending() == 1
    (i, table, row), = ob.pending()
    assert table == "audio_levels" and row["laeq_db"] == 61.2
    ob.mark_sent([i])
    assert ob.count_pending() == 0


def test_outbox_rejects_unknown_columns(tmp_path):
    ob = LocalOutbox(str(tmp_path / "x.db"))
    with pytest.raises(ValueError):
        ob.enqueue("vehicle_events", {"oops": 1})
    with pytest.raises(ValueError):
        ob.enqueue("not_a_table", {})


def test_build_insert_only_uses_present_columns():
    sql, params = build_insert("audio_levels", {"session_id": "s", "ts": "t", "laeq_db": 1.0})
    assert "lzeq_db" not in sql and "ON CONFLICT" in sql and params == ["s", "t", 1.0]


def test_local_only_mode(tmp_path):
    db = Database(str(tmp_path / "x.db"), postgres_dsn="")
    db.start_session("collect", "test street")
    db.add_vehicle_event(make_event())
    db.end_session()
    assert db.pending() == 3
    db.close()


@pytest.mark.skipif(not os.environ.get("PG_TEST_DSN"), reason="PG_TEST_DSN not set")
def test_sync_to_postgres(tmp_path):
    import psycopg
    dsn = os.environ["PG_TEST_DSN"]
    db = Database(str(tmp_path / "x.db"), postgres_dsn=dsn, sync_interval_s=0.2)
    sid = db.start_session("collect", "test street", notes="pytest")
    t0 = time.time()
    events = [make_event(t0), make_event(t0 + 1), make_event(t0 + 30, "bus")]
    for e in events:
        db.add_vehicle_event(e)
    for k in range(80):   # 10 s of dB samples at 8 Hz
        db.add_audio_level(t0 + k * 0.125, 60 + (k % 8))
    db.end_session()
    # resend one event: must not duplicate
    db.add_vehicle_event(events[0])
    deadline = time.time() + 10
    while db.pending() and time.time() < deadline:
        time.sleep(0.2)
    assert db.pending() == 0
    db.close()

    with psycopg.connect(dsn) as conn:
        n = conn.execute("SELECT count(*) FROM vehicle_events WHERE session_id=%s",
                         (sid,)).fetchone()[0]
        assert n == 3
        ended = conn.execute("SELECT ended_at, notes FROM sessions WHERE session_id=%s",
                             (sid,)).fetchone()
        assert ended[0] is not None and ended[1] == "pytest"
        iso = conn.execute("SELECT count(*) FROM isolated_vehicle_events WHERE session_id=%s",
                           (sid,)).fetchone()[0]
        assert iso == 1    # the two cars 1 s apart are not isolated; the bus is
        leq = conn.execute("SELECT leq_db FROM noise_per_minute WHERE session_id=%s",
                           (sid,)).fetchall()
        assert all(60 < row[0] < 68 for row in leq)


@pytest.mark.skipif(not os.environ.get("PG_TEST_DSN"), reason="PG_TEST_DSN not set")
def test_sound_and_vehicle_views(tmp_path):
    """Vehicles + dB levels + clips reach PostgreSQL and join in the views."""
    import psycopg
    import uuid as _uuid
    dsn = os.environ["PG_TEST_DSN"]
    db = Database(str(tmp_path / "x.db"), postgres_dsn=dsn, sync_interval_s=0.2)
    sid = db.start_session("collect", "views test")
    t0 = time.time()
    car, bus = make_event(t0 + 5, "car"), make_event(t0 + 20, "bus")
    db.add_vehicle_event(car)
    db.add_vehicle_event(bus)
    for k in range(int(30 / 0.125)):                 # 30 s of levels, peaks at each vehicle
        ts = t0 + k * 0.125
        la = 55.0 + (20 if abs(ts - car.t_pass) < 0.5 else 0) + (25 if abs(ts - bus.t_pass) < 0.5 else 0)
        db.add_audio_level(ts, la, la + 5)
    from noise_monitor.events import iso_utc
    db.add_audio_clip({"clip_uuid": str(_uuid.uuid4()), "event_uuid": car.event_uuid,
                       "t_start": iso_utc(car.t_pass - 2.5), "t_end": iso_utc(car.t_pass + 2.5),
                       "file_path": "data/clips/car.wav", "sample_rate": 16000,
                       "peak_laeq_db": 75.0, "label": "car", "label_source": "camera"})
    db.add_audio_clip({"clip_uuid": str(_uuid.uuid4()), "event_uuid": None,
                       "t_start": iso_utc(t0 + 10), "t_end": iso_utc(t0 + 15),
                       "file_path": "data/clips/bg.wav", "sample_rate": 16000,
                       "peak_laeq_db": 55.0, "label": "background", "label_source": "camera"})
    db.end_session()
    deadline = time.time() + 15
    while db.pending() and time.time() < deadline:
        time.sleep(0.2)
    assert db.pending() == 0
    db.close()

    with psycopg.connect(dsn) as conn:
        rows = dict(conn.execute(
            "SELECT final_class, round(peak_laeq_db::numeric, 1) FROM vehicle_noise "
            "WHERE session_id = %s", (sid,)).fetchall())
        assert rows == {"car": 75.0, "bus": 80.0}
        clips = conn.execute("SELECT train_label, clean FROM training_clips "
                             "WHERE session_id = %s ORDER BY train_label", (sid,)).fetchall()
        assert clips == [("background", True), ("car", True)]


@pytest.mark.skipif(not os.environ.get("PG_TEST_DSN"), reason="PG_TEST_DSN not set")
def test_one_bad_row_does_not_block_sync(tmp_path):
    """A row PostgreSQL refuses (unknown vehicle class) is set aside; the rest still syncs."""
    import psycopg
    dsn = os.environ["PG_TEST_DSN"]
    db = Database(str(tmp_path / "x.db"), postgres_dsn=dsn, sync_interval_s=0.2)
    sid = db.start_session("collect", "bad row test")
    t0 = time.time()
    db.add_vehicle_event(make_event(t0, "spaceship"))      # not in vehicle_classes
    good = make_event(t0 + 10, "car")
    db.add_vehicle_event(good)
    deadline = time.time() + 10
    while db.pending() and time.time() < deadline:
        time.sleep(0.2)
    assert db.pending() == 0 and db.outbox.count_failed() == 1
    db.close()
    with psycopg.connect(dsn) as conn:
        n = conn.execute("SELECT count(*) FROM vehicle_events WHERE session_id=%s",
                         (sid,)).fetchone()[0]
        assert n == 1
