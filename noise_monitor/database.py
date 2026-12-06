"""Storage: local SQLite "outbox" on the Jetson + sync to PostgreSQL on the host PC.

Why two databases?
  * Roadside Wi-Fi drops. If the Jetson wrote straight to the host PC, any
    dropout would lose data.
  * So every record is FIRST saved to a small SQLite file on the Jetson
    (instant, works offline). A background thread then copies new records to
    PostgreSQL whenever the host PC is reachable ("store and forward").
  * Every record has a UUID made on the Jetson, and PostgreSQL ignores a row it
    already has (ON CONFLICT), so re-sending after a dropout is always safe.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from .events import VehicleEvent, iso_utc

log = logging.getLogger(__name__)

# Which columns each table accepts, and what to do if the row already exists.
TABLES: dict[str, dict] = {
    "sessions": {
        "columns": ["session_id", "started_at", "ended_at", "mode", "location_name",
                    "latitude", "longitude", "notes"],
        "conflict": "ON CONFLICT (session_id) DO UPDATE SET "
                    "ended_at = COALESCE(EXCLUDED.ended_at, sessions.ended_at), "
                    "notes = COALESCE(EXCLUDED.notes, sessions.notes)",
    },
    "vehicle_events": {
        "columns": ["event_uuid", "session_id", "track_id", "vehicle_class",
                    "class_confidence", "t_enter", "t_pass", "t_exit", "min_distance_m",
                    "speed_kmh", "direction", "n_frames"],
        "conflict": "ON CONFLICT (event_uuid) DO NOTHING",
    },
    "audio_levels": {
        "columns": ["session_id", "ts", "laeq_db", "lzeq_db"],
        "conflict": "ON CONFLICT (session_id, ts) DO NOTHING",
    },
    "system_status": {
        "columns": ["session_id", "ts", "det_fps", "active_tracks", "events_total",
                    "audio_connected", "audio_fs_hz", "audio_laeq_db", "audio_lost_samples",
                    "audio_esp_lost", "audio_crc_errors", "audio_reboots", "db_queue"],
        "conflict": "ON CONFLICT (session_id, ts) DO NOTHING",
    },
    "audio_clips": {
        "columns": ["clip_uuid", "session_id", "event_uuid", "t_start", "t_end", "file_path",
                    "sample_rate", "peak_laeq_db", "label", "label_source", "split"],
        "conflict": "ON CONFLICT (clip_uuid) DO NOTHING",
    },
}


class LocalOutbox:
    """Append-only SQLite queue. Thread-safe."""

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")      # safe if power is cut
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS outbox (
                   id          INTEGER PRIMARY KEY AUTOINCREMENT,
                   table_name  TEXT NOT NULL,
                   payload     TEXT NOT NULL,
                   created_at  REAL NOT NULL,
                   sent_at     REAL
               )""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS outbox_unsent ON outbox(sent_at, id)")
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(outbox)")]
        if "error" not in cols:                 # older local.db files
            self.conn.execute("ALTER TABLE outbox ADD COLUMN error TEXT")
        self.lock = threading.Lock()

    def enqueue(self, table: str, row: dict) -> None:
        if table not in TABLES:
            raise ValueError(f"Unknown table {table}")
        unknown = set(row) - set(TABLES[table]["columns"])
        if unknown:
            raise ValueError(f"Unknown columns for {table}: {unknown}")
        with self.lock:
            self.conn.execute(
                "INSERT INTO outbox (table_name, payload, created_at) VALUES (?, ?, ?)",
                (table, json.dumps(row), time.time()))

    def pending(self, limit: int = 200) -> list[tuple[int, str, dict]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, table_name, payload FROM outbox WHERE sent_at IS NULL "
                "ORDER BY id LIMIT ?", (limit,)).fetchall()
        return [(i, t, json.loads(p)) for i, t, p in rows]

    def mark_sent(self, ids: list[int]) -> None:
        if not ids:
            return
        now = time.time()
        with self.lock:
            self.conn.executemany("UPDATE outbox SET sent_at = ? WHERE id = ?",
                                  [(now, i) for i in ids])

    def mark_failed(self, row_id: int, error: str) -> None:
        """PostgreSQL refused this row (e.g. an unknown label). Keep it locally, stop retrying."""
        with self.lock:
            self.conn.execute("UPDATE outbox SET sent_at = ?, error = ? WHERE id = ?",
                              (time.time(), error[:500], row_id))

    def count_failed(self) -> int:
        with self.lock:
            return self.conn.execute(
                "SELECT count(*) FROM outbox WHERE error IS NOT NULL").fetchone()[0]

    def count_pending(self) -> int:
        with self.lock:
            return self.conn.execute(
                "SELECT count(*) FROM outbox WHERE sent_at IS NULL").fetchone()[0]

    def close(self) -> None:
        with self.lock:
            self.conn.close()


def build_insert(table: str, row: dict) -> tuple[str, list]:
    """INSERT statement for one row. Table/column names come only from TABLES."""
    spec = TABLES[table]
    cols = [c for c in spec["columns"] if c in row]
    placeholders = ", ".join(["%s"] * len(cols))
    sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
           f"{spec['conflict']}")
    return sql, [row[c] for c in cols]


class PostgresSync(threading.Thread):
    """Background thread: copies unsent outbox rows to PostgreSQL."""

    def __init__(self, outbox: LocalOutbox, dsn: str, interval_s: float = 2.0,
                 batch_size: int = 200):
        super().__init__(daemon=True, name="pg-sync")
        self.outbox, self.dsn = outbox, dsn
        self.interval, self.batch = interval_s, batch_size
        self.stop_event = threading.Event()
        self.conn = None
        self.connected = False

    def _connect(self):
        import psycopg
        self.conn = psycopg.connect(self.dsn, connect_timeout=3)
        self.connected = True
        log.info("Connected to PostgreSQL")

    def sync_once(self) -> int:
        """Send one batch. Returns how many rows were sent."""
        if self.conn is None:
            self._connect()
        rows = self.outbox.pending(self.batch)
        if not rows:
            return 0
        import psycopg
        try:
            with self.conn.transaction():
                with self.conn.cursor() as cur:
                    for _, table, row in rows:
                        sql, params = build_insert(table, row)
                        cur.execute(sql, params)
        except (psycopg.errors.DataError, psycopg.errors.IntegrityError,
                psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
            # One bad row must not block everything behind it: retry one by one.
            return self._sync_row_by_row(rows)
        self.outbox.mark_sent([i for i, _, _ in rows])
        return len(rows)

    def _sync_row_by_row(self, rows) -> int:
        import psycopg
        ok = []
        for row_id, table, row in rows:
            sql, params = build_insert(table, row)
            try:
                with self.conn.transaction():
                    self.conn.execute(sql, params)
                ok.append(row_id)
            except (psycopg.errors.DataError, psycopg.errors.IntegrityError,
                    psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as exc:
                log.warning("PostgreSQL refused a %s row (kept in local.db): %s",
                            table, str(exc).splitlines()[0])
                self.outbox.mark_failed(row_id, str(exc))
        self.outbox.mark_sent(ok)
        return len(rows)

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                while self.sync_once() == self.batch:   # drain a backlog quickly
                    pass
            except Exception as exc:   # network down, host PC off, etc.
                if self.connected:
                    log.warning("PostgreSQL sync paused: %s (data is kept locally)", exc)
                self.connected = False
                if self.conn is not None:
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                    self.conn = None
            self.stop_event.wait(self.interval)

    def stop(self, final_flush_timeout_s: float = 5.0) -> None:
        self.stop_event.set()
        self.join(timeout=final_flush_timeout_s)
        try:   # one last attempt so the session end time reaches the host
            self.sync_once()
        except Exception:
            pass
        if self.conn is not None:
            self.conn.close()


class Database:
    """What the rest of the program uses."""

    def __init__(self, local_path: str, postgres_dsn: str = "", sync_interval_s: float = 2.0,
                 batch_size: int = 200):
        self.outbox = LocalOutbox(local_path)
        self.sync: Optional[PostgresSync] = None
        if postgres_dsn:
            self.sync = PostgresSync(self.outbox, postgres_dsn, sync_interval_s, batch_size)
            self.sync.start()
        else:
            log.info("Local-only mode: records stay in %s", local_path)
        self.session_id: Optional[str] = None

    def start_session(self, mode: str, location_name: str = "", latitude=None,
                      longitude=None, notes: Optional[str] = None) -> str:
        self.session_id = str(uuid.uuid4())
        self._session_row = {
            "session_id": self.session_id, "started_at": iso_utc(time.time()),
            "mode": mode, "location_name": location_name, "latitude": latitude,
            "longitude": longitude, "notes": notes}
        self.outbox.enqueue("sessions", self._session_row)
        log.info("Session %s started (%s mode)", self.session_id, mode)
        return self.session_id

    def end_session(self) -> None:
        """Re-send the session row with ended_at; PostgreSQL updates just that field."""
        if self.session_id:
            self.outbox.enqueue("sessions", {**self._session_row,
                                             "ended_at": iso_utc(time.time())})

    def add_vehicle_event(self, event: VehicleEvent) -> None:
        self.outbox.enqueue("vehicle_events", event.to_row(self.session_id))

    def add_audio_level(self, ts: float, laeq_db: float, lzeq_db: Optional[float] = None) -> None:
        self.outbox.enqueue("audio_levels", {"session_id": self.session_id, "ts": iso_utc(ts),
                                             "laeq_db": laeq_db, "lzeq_db": lzeq_db})

    def add_audio_clip(self, row: dict) -> None:
        self.outbox.enqueue("audio_clips", {"session_id": self.session_id, **row})

    def add_system_status(self, ts: float, det_fps: float, active_tracks: int,
                          events_total: int, audio: Optional[dict]) -> None:
        a = audio or {}
        self.outbox.enqueue("system_status", {
            "session_id": self.session_id, "ts": iso_utc(ts), "det_fps": round(det_fps, 2),
            "active_tracks": active_tracks, "events_total": events_total,
            "audio_connected": bool(a.get("connected")) if audio is not None else None,
            "audio_fs_hz": a.get("fs_effective"), "audio_laeq_db": a.get("last_laeq"),
            "audio_lost_samples": a.get("lost"), "audio_esp_lost": a.get("esp_lost"),
            "audio_crc_errors": a.get("crc_errors"), "audio_reboots": a.get("reboots"),
            "db_queue": self.pending()})

    def pending(self) -> int:
        return self.outbox.count_pending()

    def online(self) -> bool:
        return bool(self.sync and self.sync.connected)

    def close(self) -> None:
        if self.sync is not None:
            self.sync.stop()
        self.outbox.close()
