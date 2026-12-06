#!/usr/bin/env bash
# =====================================================================
#  laptop.sh  -  run everything from YOUR LAPTOP (Mac / Linux / Windows WSL)
#
#  First time:
#    ./laptop.sh setup          save the Jetson's SSH address, set up password-free login
#
#  Database + dashboard (Docker Desktop must be running):
#    ./laptop.sh db-up          start PostgreSQL + Grafana, open the dashboard
#    ./laptop.sh connect-db     tell the Jetson to send its data to this laptop
#    ./laptop.sh dashboard      open the dashboard  (http://localhost:3000)
#    ./laptop.sh db-down        stop them (data is kept)
#    ./laptop.sh db-schema      re-apply db/schema.sql after an update
#    ./laptop.sh db-sql         SQL prompt
#
#  Control the Jetson from here:
#    ./laptop.sh deploy         copy the latest code to the Jetson (keeps its settings + data)
#    ./laptop.sh check | start "notes" | status | log | stop      -> ./nm on the Jetson
#    ./laptop.sh nm <anything>  any other ./nm command, e.g. ./laptop.sh nm set recording.video true
#    ./laptop.sh pull [all]     copy results here (CSV, clips, logs; "all" adds video + audio)
#    ./laptop.sh ssh            open a shell on the Jetson in the project folder
#
#  Analysis (after ./laptop.sh pull):
#    ./laptop.sh analyze        report + figures in analysis_out/ (add --hand-counts file.csv)
# =====================================================================

set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR" || exit 1
CONF="$DIR/.laptop.env"
JETSON=""
REMOTE_DIR="noise_monitor"            # relative to the Jetson user's home folder
# shellcheck disable=SC1090
[ -f "$CONF" ] && source "$CONF"
COMPOSE=(docker compose -f "$DIR/db/docker-compose.yml")

G=$'\033[32m'; R=$'\033[31m'; B=$'\033[1m'; N=$'\033[0m'
usage() { sed -n '3,27p' "$0" | sed 's/^# \{0,1\}//'; }

need_jetson() {
  if [ -z "$JETSON" ]; then
    echo "The Jetson's SSH address isn't saved yet."; cmd_setup
  fi
}

open_url() {
  if command -v open >/dev/null; then open "$1"
  elif command -v xdg-open >/dev/null; then xdg-open "$1" >/dev/null 2>&1
  elif command -v explorer.exe >/dev/null; then explorer.exe "$1"
  else echo "Open $1 in your browser"; fi
}

remote_nm() {
  need_jetson
  local args=""
  for a in "$@"; do args+=" $(printf %q "$a")"; done
  ssh -t "$JETSON" "cd ~/$REMOTE_DIR && ./nm$args"
}

# ---------------------------------------------------------------- setup
cmd_setup() {
  read -r -p "Jetson SSH address [${JETSON:-e.g. victorvictor@jetson-vpliu}]: " ans
  JETSON="${ans:-$JETSON}"
  [ -z "$JETSON" ] && { echo "Nothing entered."; exit 1; }
  printf 'JETSON=%q\nREMOTE_DIR=%q\n' "$JETSON" "$REMOTE_DIR" > "$CONF"
  echo "Saved to .laptop.env"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$JETSON" true 2>/dev/null; then
    echo "${G}Password-free SSH already works.${N}"
  else
    echo "Setting up password-free SSH (you'll type the Jetson password one last time)..."
    [ -f "$HOME/.ssh/id_ed25519.pub" ] || ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519"
    ssh-copy-id -i "$HOME/.ssh/id_ed25519.pub" "$JETSON"
  fi
}

# ---------------------------------------------------------------- database
cmd_db_up() {
  command -v docker >/dev/null || { echo "${R}Docker not found.${N} Install Docker Desktop and start it."; exit 1; }
  docker info >/dev/null 2>&1 || { echo "${R}Docker isn't running.${N} Start Docker Desktop, then try again."; exit 1; }
  "${COMPOSE[@]}" up -d || exit 1
  echo -n "Waiting for the database"
  for _ in $(seq 1 60); do
    "${COMPOSE[@]}" exec -T postgres pg_isready -U noise -d noise >/dev/null 2>&1 && break
    echo -n "."; sleep 1
  done
  echo
  echo -n "Waiting for the dashboard"
  for _ in $(seq 1 60); do
    curl -s -o /dev/null http://localhost:3000/api/health && break
    echo -n "."; sleep 1
  done
  echo
  echo "${G}Database and dashboard are running.${N}"
  echo "  Dashboard: http://localhost:3000   (log in as admin / admin only to edit)"
  echo "  Next: ./laptop.sh connect-db   so the Jetson sends its data here"
  open_url http://localhost:3000
}

cmd_connect_db() {
  need_jetson
  # Ask the Jetson which address it sees this laptop at (works on any network).
  local ip
  ip=$(ssh "$JETSON" 'echo ${SSH_CLIENT%% *}' 2>/dev/null)
  [ -z "$ip" ] && { echo "${R}Couldn't reach the Jetson over SSH.${N}"; exit 1; }
  local pw="noise"
  [ -f "$DIR/db/.env" ] && pw=$(grep -E '^POSTGRES_PASSWORD=' "$DIR/db/.env" | cut -d= -f2- || echo noise)
  local dsn="postgresql://noise:${pw:-noise}@${ip}:5432/noise"
  echo "This laptop is ${B}$ip${N} as seen from the Jetson."
  ssh "$JETSON" "cd ~/$REMOTE_DIR && ./nm set database.postgres_dsn $(printf %q "$dsn")"
  echo "Testing the connection from the Jetson..."
  remote_nm check 2>/dev/null | grep -i "database" || true
  echo "If it says NOT reachable: allow incoming connections on port 5432 in your laptop's firewall,"
  echo "and make sure the Jetson and laptop are on the same network."
  echo "A recording that's already running picks this up after ./laptop.sh stop + start."
}

cmd_db_schema() {
  "${COMPOSE[@]}" exec -T postgres psql -q -U noise -d noise -v ON_ERROR_STOP=1 < "$DIR/db/schema.sql" \
    && echo "${G}Schema up to date.${N}"
}

cmd_db_reset() {
  echo "${R}This deletes ALL data in the laptop database (the Jetson's local copy is not touched).${N}"
  read -r -p "Type DELETE to confirm: " ans
  [ "$ans" = "DELETE" ] || { echo "Cancelled."; exit 0; }
  "${COMPOSE[@]}" down -v && cmd_db_up
}

# ---------------------------------------------------------------- jetson
cmd_deploy() {
  need_jetson
  command -v rsync >/dev/null || { echo "rsync not found (Windows: use WSL)"; exit 1; }
  rsync -az --info=stats1 \
    --exclude /config.yaml --exclude /data/ --exclude /models/ --exclude '*.engine' --exclude '*.pt' \
    --exclude /.laptop.env --exclude /db/.env --exclude /results/ \
    --exclude __pycache__/ --exclude .pytest_cache/ --exclude .git/ \
    "$DIR/" "$JETSON:$REMOTE_DIR/" || exit 1
  ssh "$JETSON" "cd ~/$REMOTE_DIR && chmod +x nm && { [ -f config.yaml ] || cp config.example.yaml config.yaml; } && ./nm migrate-config | head -1"
  echo "${G}Code updated on the Jetson${N} (its config.yaml, data and models were left alone)."
  echo "If the Jetson is recording, restart it to use the new code: ./laptop.sh stop && ./laptop.sh start"
}

cmd_pull() {
  need_jetson
  mkdir -p "$DIR/results"
  remote_nm export >/dev/null 2>&1 || true
  local what=(export clips logs)
  [ "${1:-}" = "all" ] && what+=(video audio)
  for d in "${what[@]}"; do
    rsync -az "$JETSON:$REMOTE_DIR/data/$d" "$DIR/results/" 2>/dev/null && echo "  results/$d"
  done
  echo "${G}Copied to results/${N}"
}

# ---------------------------------------------------------------- main
c="${1:-help}"; shift || true
case "$c" in
  setup)       cmd_setup ;;
  db-up)       cmd_db_up ;;
  db-down)     "${COMPOSE[@]}" down && echo "Stopped (data kept)." ;;
  db-schema)   cmd_db_schema ;;
  db-sql)      "${COMPOSE[@]}" exec postgres psql -U noise -d noise ;;
  db-reset)    cmd_db_reset ;;
  dashboard)   open_url http://localhost:3000 ;;
  connect-db)  cmd_connect_db ;;
  deploy)      cmd_deploy ;;
  pull)        cmd_pull "$@" ;;
  analyze)     python3 analysis/analyze.py --data results --out analysis_out "$@" > /dev/null \
                 && echo "Report: analysis_out/report.md (+ figures)" && open_url analysis_out/report.md ;;
  ssh)         need_jetson; ssh -t "$JETSON" "cd ~/$REMOTE_DIR && exec bash -l" ;;
  check|start|stop|status|log) remote_nm "$c" "$@" ;;
  nm)          remote_nm "$@" ;;
  help|-h|--help) usage ;;
  *) echo "Unknown command: $c"; echo; usage; exit 1 ;;
esac
