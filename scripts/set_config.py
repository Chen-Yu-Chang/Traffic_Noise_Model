"""./nm set <key> <value>   e.g.  ./nm set recording.video true"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noise_monitor.config import load_config, set_value  # noqa: E402

if len(sys.argv) == 2:                     # ./nm get key
    node = load_config("config.yaml")
    for k in sys.argv[1].split("."):
        node = node[k]
    print(node)
    sys.exit()
if len(sys.argv) != 3:
    sys.exit("usage: ./nm set <section.key> <value>   e.g. ./nm set recording.video true")
set_value("config.yaml", sys.argv[1], sys.argv[2])
node = load_config("config.yaml")
for k in sys.argv[1].split("."):
    node = node[k]
print(f"{sys.argv[1]} = {node!r}")
