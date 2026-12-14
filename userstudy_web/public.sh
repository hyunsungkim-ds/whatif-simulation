#!/usr/bin/env bash
# Run the study server with the q3 generation service and expose it through a Cloudflare quick tunnel.
#   ./public.sh start    start the service, the server and the tunnel, print the public URL
#   ./public.sh stop     stop all three
#   ./public.sh status   show the current URL if running
#   ./public.sh restart-server   reload server.py code, keep the tunnel and its URL
#   ./public.sh restart-sim      reload sim/service.py (the model), keep the server and the tunnel
#   ./public.sh redirect         point the GitHub Pages link (tools/redirect.sh) at the current URL
# The public URL changes on every start. ADMIN_ID / ADMIN_PASSWORD are passed through to server.py and kept in
# run/admin.env (mode 600), so later starts and restart-server reuse them until they are passed again.
# The service runs in SIM_PYTHON (the conda env of whatif-simulation's requirements.txt) on SIM_GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RUN="$ROOT/run"
PORT="${PORT:-8791}"
SIM_PORT="${SIM_PORT:-8794}"
SIM_PYTHON="${SIM_PYTHON:-$HOME/miniconda3/envs/whatif/bin/python}"
SIM_GPU="${SIM_GPU:-0}"
SIM_MODES="${SIM_MODES:-50}"  # completions per pick
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CLOUDFLARED="${CLOUDFLARED:-/shared/dhyeonk/tools/cloudflared/cloudflared}"

alive() { [[ -f "$RUN/$1.pid" ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

url() { grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$RUN/tunnel.log" 2>/dev/null | head -1; }

start() {
  if alive server || alive tunnel; then
    echo "Already running. Use: $0 stop"; status; exit 1
  fi
  mkdir -p "$RUN"
  start_sim || { stop; exit 1; }
  start_server || { stop; exit 1; }

  setsid nohup "$CLOUDFLARED" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" \
    >"$RUN/tunnel.log" 2>&1 < /dev/null &
  echo $! >"$RUN/tunnel.pid"
  for _ in $(seq 60); do
    [[ -n "$(url)" ]] && break
    sleep 0.5
  done
  if [[ -z "$(url)" ]]; then echo "Tunnel failed:"; tail -20 "$RUN/tunnel.log"; stop; exit 1; fi
  echo "$(url)"
  redirect || echo "GitHub Pages link not updated; run: $0 redirect"
}

redirect() {
  [[ -n "$(url)" ]] || { echo "Tunnel is not running"; return 1; }
  "$ROOT/tools/redirect.sh" "$(url)"
}

start_sim() {
  CUDA_VISIBLE_DEVICES="$SIM_GPU" setsid nohup "$SIM_PYTHON" "$ROOT/sim/service.py" --port "$SIM_PORT" --modes "$SIM_MODES" \
    >>"$RUN/sim.log" 2>&1 < /dev/null &
  echo $! >"$RUN/sim.pid"
  for _ in $(seq 120); do  # loading the model
    curl -fsS "http://127.0.0.1:$SIM_PORT/health" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "Generation service failed:"; tail -20 "$RUN/sim.log"; return 1
}

restart_sim() {
  if alive sim; then
    kill "$(cat "$RUN/sim.pid")"
    for _ in $(seq 20); do alive sim || break; sleep 0.25; done
  fi
  rm -f "$RUN/sim.pid"
  start_sim && status
}

load_admin() {
  local file="$RUN/admin.env"
  if [[ -n "${ADMIN_PASSWORD:-}" ]]; then
    (umask 077; printf 'ADMIN_ID=%q\nADMIN_PASSWORD=%q\n' "${ADMIN_ID:-admin}" "$ADMIN_PASSWORD" >"$file")
  elif [[ -f "$file" ]]; then
    source "$file"
  else
    echo "Warning: the admin password is the public default. Set it with ADMIN_PASSWORD=... $0 restart-server"
  fi
  export ADMIN_ID="${ADMIN_ID:-admin}" ADMIN_PASSWORD="${ADMIN_PASSWORD:-1234}"
}

start_server() {
  mkdir -p "$RUN"
  load_admin
  SIM_URL="http://127.0.0.1:$SIM_PORT" setsid nohup python3 "$ROOT/server.py" --host 127.0.0.1 --port "$PORT" \
    >>"$RUN/server.log" 2>&1 < /dev/null &
  echo $! >"$RUN/server.pid"
  for _ in $(seq 20); do
    curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "Server failed:"; tail -20 "$RUN/server.log"; return 1
}

restart_server() {
  if alive server; then
    kill "$(cat "$RUN/server.pid")"
    for _ in $(seq 20); do alive server || break; sleep 0.25; done
  fi
  rm -f "$RUN/server.pid"
  start_server && status
}

stop() {
  for name in tunnel server sim; do
    if alive "$name"; then kill "$(cat "$RUN/$name.pid")"; fi
    rm -f "$RUN/$name.pid"
  done
}

status() {
  if alive server && alive tunnel; then echo "running  $(url)"; else echo "stopped"; fi
  if alive sim; then echo "generation service running on $SIM_PORT"; else echo "generation service stopped"; fi
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  restart-server) restart_server ;;
  restart-sim) restart_sim ;;
  redirect) redirect ;;
  *) echo "Usage: $0 start|stop|status|restart-server|restart-sim|redirect"; exit 2 ;;
esac
