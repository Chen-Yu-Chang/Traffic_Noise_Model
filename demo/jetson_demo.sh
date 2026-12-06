#!/usr/bin/env bash
# Run ON THE JETSON:  bash demo/jetson_demo.sh      (Ctrl+C to stop)
# Listens to the ESP32 microphone and serves the demo page on port 8050.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
VENV="${NM_VENV:-$HOME/noise-env}"
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
if tmux has-session -t noise 2>/dev/null; then
  echo "A recording is running and is using the microphone. Stop it first:  ./nm stop"
  exit 1
fi
[ -f demo/bus_model.json ] || { echo "demo/bus_model.json is missing (copy the demo folder again)"; exit 1; }
exec python3 demo/live_demo.py --mic "$@"
