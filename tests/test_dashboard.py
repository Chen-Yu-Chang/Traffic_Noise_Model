"""Checks the Grafana dashboard: its structure, and that EVERY query runs on the real schema.

Grafana's macros are replaced the same way Grafana does it for PostgreSQL, then
each query runs against a test database filled with a fake session
(needs PG_TEST_DSN, like test_database.py).
"""

import json
import os
import re
import time
import uuid
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "db" / "grafana" / "dashboards" / "noise_monitor.json"
KNOWN_MACROS = {"$__timeFilter", "$__timeGroupAlias", "$__interval"}


def all_targets(dash):
    for p in dash["panels"]:
        for t in p["targets"]:
            yield p["title"], t
    for a in dash["annotations"]["list"]:
        if "target" in a:
            yield "annotation: " + a["name"], a["target"]


def test_dashboard_structure():
    dash = json.loads(DASH.read_text())
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    for p in dash["panels"]:
        g = p["gridPos"]
        assert g["x"] + g["w"] <= 24, p["title"]
        assert p["datasource"]["uid"] == "noise-pg"
    for title, t in all_targets(dash):
        assert t["rawSql"].strip(), title
        assert t["datasource"]["uid"] == "noise-pg", title
        for m in re.findall(r"\$__\w+", t["rawSql"]):
            assert m in KNOWN_MACROS, f"{title}: unknown macro {m}"
    var_names = {v["name"] for v in dash["templating"]["list"]}
    for title, t in all_targets(dash):
        for v in re.findall(r"\$(?!__)(\w+)", t["rawSql"]):
            assert v in var_names, f"{title}: unknown variable ${v}"


def expand(sql, t_from, t_to, interval_s=1.0, loud_margin="8"):
    """Replace Grafana macros like the PostgreSQL data source does."""
    def time_filter(m):
        return f"{m.group(1)} BETWEEN '{t_from}' AND '{t_to}'"

    def group_alias(m):
        col, iv = m.group(1).strip(), m.group(2).strip().strip("'")
        if iv == "$__interval":
            secs = interval_s
        else:
            num, unit = re.match(r"([\d.]+)(ms|s|m|h)", iv).groups()
            secs = float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
        return f'floor(extract(epoch from {col})/{secs})*{secs} AS "time"'

    sql = re.sub(r"\$__timeFilter\(([^)]+)\)", time_filter, sql)
    sql = re.sub(r"\$__timeGroupAlias\(([^,]+),([^)]+)\)", group_alias, sql)
    return sql.replace("$loud_margin", loud_margin)


@pytest.mark.skipif(not os.environ.get("PG_TEST_DSN"), reason="PG_TEST_DSN not set")
def test_every_dashboard_query_runs(tmp_path):
    import psycopg
    from noise_monitor.database import Database
    from noise_monitor.events import VehicleEvent, iso_utc

    dsn = os.environ["PG_TEST_DSN"]
    db = Database(str(tmp_path / "x.db"), postgres_dsn=dsn, sync_interval_s=0.2)
    sid = db.start_session("collect", "dashboard test", notes="dashboard")
    now = time.time()
    t0 = now - 600                                          # last 10 minutes
    classes = ["car"] * 12 + ["bus"] * 3 + ["truck"]
    passes = []
    for k, cls in enumerate(classes):
        tp = t0 + 20 + k * 30
        e = VehicleEvent(str(uuid.uuid4()), k, cls, 0.8, tp - 1, tp, tp + 1, 6.0, 30.0 + k,
                         "left_to_right", 20)
        db.add_vehicle_event(e)
        passes.append((tp, cls, k))
    for i in range(int(600 / 0.125)):
        ts = t0 + i * 0.125
        la = 55.0
        for tp, cls, k in passes:
            if abs(ts - tp) < 0.6:
                la = {"car": 70.0, "bus": 78.0, "truck": 80.0}[cls] + (12 if k == 5 else 0)
        db.add_audio_level(ts, la, la + 5)
    for k in range(60):                                     # health rows every 10 s
        db.add_system_status(t0 + k * 10, 14.8, 1, k, {
            "connected": True, "fs_effective": 16012.0, "last_laeq": 56.0,
            "lost": 256 * (k // 30), "esp_lost": 0, "crc_errors": 0, "reboots": 0})
    db.add_audio_clip({"clip_uuid": str(uuid.uuid4()), "event_uuid": None,
                       "t_start": iso_utc(t0 + 5), "t_end": iso_utc(t0 + 10),
                       "file_path": "bg.wav", "sample_rate": 16000, "peak_laeq_db": 55.0,
                       "label": "background", "label_source": "camera"})
    deadline = time.time() + 30
    while db.pending() and time.time() < deadline:
        time.sleep(0.3)
    assert db.pending() == 0
    db.close()

    dash = json.loads(DASH.read_text())
    t_from, t_to = iso_utc(t0 - 1), iso_utc(time.time() + 1)
    results = {}
    with psycopg.connect(dsn) as conn:
        for title, t in all_targets(dash):
            rows = conn.execute(expand(t["rawSql"], t_from, t_to)).fetchall()
            results[title if t["refId"] in ("A", "Anno") else f"{title} [{t['refId']}]"] = rows

    assert results["Vehicles counted"][0][0] >= 16
    assert results["Buses & trucks"][0][0] >= 4
    assert results["Unusually loud"][0][0] >= 1                 # car #5 was 12 dB louder
    loud = results["Unusually loud vehicles"]
    assert any(r[1] == "car" and r[3] >= 8 for r in loud)
    assert 50 < results["Average level (time range)"][0][0] < 100   # other test runs share the DB
    assert results["Last audio received"][0][0] < 120
    by_type = dict(results["How loud is each type? (avg peak dB(A))"])
    assert float(by_type["truck"]) > float(by_type["bus"]) > float(by_type["car"]) - 1
    assert len(results["Latest vehicles"]) >= 16
    clips = {r[0]: (r[1], r[2]) for r in results["Training clips for the sound model"]}
    assert clips["background"][0] >= 1 and clips["background"][1] >= clips["background"][0]
    assert len(results["annotation: Vehicles passing"]) >= 16
    assert abs(results["Detection speed"][-1][1] - 14.8) < 0.01
    assert results["Mic sample rate"][-1][1] == 16012.0
    assert results["Mic samples lost"][0][0] >= 256
    assert results["Waiting to upload"][-1][1] >= 0
    level_title = "Sound level, dB(A) (dashed marks = vehicles passing)"
    assert len(results[level_title]) > 100                      # 1 s buckets over 10 min
    assert 9 <= len(results[level_title + " [B]"]) <= 12         # 1-minute Leq
