"""Settings = config.default.yaml (all defaults, replaced by updates)
           + config.yaml          (YOUR values; only what you want to change).

Your file wins wherever both set the same key. Because updates only replace
config.default.yaml, new settings show up automatically and your own values
are never overwritten.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / "config.default.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(user_path: str | Path = "config.yaml") -> dict:
    cfg = yaml.safe_load(DEFAULTS.read_text()) if DEFAULTS.exists() else {}
    p = Path(user_path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if p.exists():
        cfg = deep_merge(cfg, yaml.safe_load(p.read_text()) or {})
    return cfg


HEADER = """# Your settings. Only put here what you want to change; everything else comes
# from config.default.yaml. Change values with:  ./nm set <key> <value>
#   e.g.  ./nm set site.location_name "Forbes Ave at Morewood"
"""


def set_value(user_path: str | Path, dotted_key: str, value) -> None:
    """Set e.g. 'audio.calibration_offset_db' in config.yaml (creates sections as needed)."""
    p = Path(user_path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    data = (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}
    if isinstance(value, str):
        try:                                   # "0.5" -> 0.5, "true" -> True, "" stays ""
            parsed = yaml.safe_load(value)
            value = parsed if parsed is not None or value.strip() in ("null", "~") else value
        except yaml.YAMLError:
            pass
    node = data
    *parents, last = dotted_key.split(".")
    for k in parents:
        node = node.setdefault(k, {})
    node[last] = value
    p.write_text(HEADER + "\n" + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


# ---------------------------------------------------------------- old config files
# Before v0.4.0, config.yaml was a full copy of every setting. These were the defaults
# in that file. Values that still match them were never changed by the user, so they
# are dropped; that lets newer defaults (e.g. track_timeout_s 2.5) take effect.
LEGACY_DEFAULTS = {
    "site": {"location_name": "Forbes Ave near campus", "latitude": None, "longitude": None},
    "camera": {"width": 848, "height": 480, "fps": 30, "enable_depth": True},
    "detector": {"model": "models/yolo11n.engine", "fallback_model": "yolo11n.pt", "imgsz": 640,
                 "conf": 0.35, "iou": 0.5, "tracker": "bytetrack.yaml",
                 "process_every_n_frames": 2,
                 "classes": {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}},
    "events": {"track_timeout_s": 1.0, "min_frames": 5, "depth_roi_fraction": 0.4,
               "max_valid_depth_m": 20.0, "min_speed_points": 4, "max_speed_kmh": 120.0},
    "database": {"local_path": "data/local.db",
                 "postgres_dsn": "postgresql://noise:noise@192.168.8.100:5432/noise",
                 "sync_interval_s": 2.0, "batch_size": 200},
    "recording": {"video": False, "video_dir": "data/video", "segment_minutes": 5,
                  "video_scale": 0.5},
}


def is_legacy(user: dict) -> bool:
    return all(k in user for k in ("camera", "detector", "events", "recording"))


def _diff(user: dict, ref: dict) -> dict:
    out = {}
    for k, v in user.items():
        if k in ref and isinstance(v, dict) and isinstance(ref[k], dict):
            d = _diff(v, ref[k])
            if d:
                out[k] = d
        elif k not in ref or ref[k] != v:
            out[k] = v
    return out


def migrate(user_path: str | Path = "config.yaml") -> str:
    """Shrink an old full config.yaml to only the user's own changes (a backup is kept)."""
    p = Path(user_path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.exists():
        return "no config.yaml (nothing to migrate)"
    user = yaml.safe_load(p.read_text()) or {}
    if not is_legacy(user):
        return "config.yaml is already in the new format"
    keep = _diff(user, LEGACY_DEFAULTS)
    backup = p.with_name(f"config.yaml.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    backup.write_text(p.read_text())
    p.write_text(HEADER + "\n" + (yaml.safe_dump(keep, sort_keys=False, allow_unicode=True)
                                   if keep else "{}\n"))
    return (f"config.yaml migrated (backup: {backup.name}). Kept your changes:\n"
            + (yaml.safe_dump(keep, sort_keys=False) if keep else "  (none)\n"))
