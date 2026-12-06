"""./nm migrate-config : shrink an old full config.yaml to only your own changes (keeps a backup)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.config import migrate  # noqa: E402

print(migrate("config.yaml"))
