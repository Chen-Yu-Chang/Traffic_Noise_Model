#!/usr/bin/env bash
# =====================================================================
#  demo/laptop_demo.sh  -  run the "Bus or car?" demo from YOUR LAPTOP
#
#    demo/laptop_demo.sh offline     no hardware: quiz clips + what the model hears, in the browser
#    demo/laptop_demo.sh live        copy the demo to the Jetson, start it there (live mic),
#                                    and open the page here (http://localhost:8050)
#    demo/laptop_demo.sh deploy      only copy the demo folder to the Jetson
#
#  Uses the Jetson address saved by ./laptop.sh setup (.laptop.env).
# =====================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
JETSON=""; REMOTE_DIR="noise_monitor"
# shellcheck disable=SC1091
[ -f .laptop.env ] && source .laptop.env
URL="http://localhost:8050"

open_url() {
  if command -v open >/dev/null; then open "$1"
  elif command -v xdg-open >/dev/null; then xdg-open "$1" >/dev/null 2>&1
  elif command -v explorer.exe >/dev/null; then explorer.exe "$1"
  else echo "Open $1 in your browser"; fi
}
need_jetson() { [ -n "$JETSON" ] || { echo "Jetson address not saved: run ./laptop.sh setup first"; exit 1; }; }

deploy() {
  need_jetson
  rsync -az --exclude __pycache__/ "$ROOT/demo/" "$JETSON:$REMOTE_DIR/demo/" || exit 1
  echo "Demo copied to the Jetson ($REMOTE_DIR/demo)."
}

case "${1:-help}" in
  offline)
    (sleep 3; open_url "$URL") &
    python3 demo/live_demo.py "${@:2}" ;;
  deploy) deploy ;;
  live)
    deploy
    echo "Starting the live demo on the Jetson (Ctrl+C here stops it)..."
    (sleep 6; open_url "$URL") &
    ssh -t -L 8050:localhost:8050 "$JETSON" "cd ~/$REMOTE_DIR && bash demo/jetson_demo.sh ${*:2}" ;;
  *) sed -n '3,10p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
