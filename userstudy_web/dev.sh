#!/usr/bin/env bash
# Development copy: the study server on 127.0.0.1:8792 and the generation service on 127.0.0.1:8793.
# It never touches the deployed copy (../userstudy_ui), its tunnel, or the GitHub Pages link.
#   ./dev.sh start     start both
#   ./dev.sh stop      stop both (and the dev tunnel)
#   ./dev.sh restart   reload the code of both (the dev tunnel and its URL stay)
#   ./dev.sh status
#   ./dev.sh tunnel    also open a separate Cloudflare quick tunnel to 8792 and print its URL
# SIM_PYTHON is the conda env of whatif-simulation's requirements.txt (torch, numpy, pandas, matplotlib).
# The model runs on SIM_GPU (CUDA_VISIBLE_DEVICES), or on the CPU if no GPU is visible.
# SIM_MODES is the number of completions per pick (default 50); see sim/service.py for which one is shown.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RUN="$ROOT/run"
PORT="${PORT:-8792}"
SIM_PORT="${SIM_PORT:-8793}"
SIM_PYTHON="${SIM_PYTHON:-$HOME/miniconda3/envs/whatif/bin/python}"
SIM_GPU="${SIM_GPU:-0}"
SIM_MODES="${SIM_MODES:-50}"  # completions per pick; e.g. SIM_MODES=100 ./dev.sh restart
CLOUDFLARED="${CLOUDFLARED:-/shared/dhyeonk/tools/cloudflared/cloudflared}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

alive() { [[ -f "$RUN/$1.pid" ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

wait_health() {
  for _ in $(seq 40); do
    curl -fsS "$1" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  return 1
}

start() {
  mkdir -p "$RUN"
  if ! alive sim; then
    CUDA_VISIBLE_DEVICES="$SIM_GPU" setsid nohup "$SIM_PYTHON" "$ROOT/sim/service.py" --port "$SIM_PORT" --modes "$SIM_MODES" \
      >>"$RUN/sim.log" 2>&1 </dev/null &
    echo $! >"$RUN/sim.pid"
    for _ in $(seq 4); do wait_health "http://127.0.0.1:$SIM_PORT/health" && break; done  # loading the model
    curl -fsS "http://127.0.0.1:$SIM_PORT/health" >/dev/null 2>&1 || { echo "Service failed:"; tail -20 "$RUN/sim.log"; exit 1; }
  fi
  if ! alive server; then
    SIM_URL="http://127.0.0.1:$SIM_PORT" setsid nohup python3 "$ROOT/server.py" --host 127.0.0.1 --port "$PORT" \
      >>"$RUN/server.log" 2>&1 </dev/null &
    echo $! >"$RUN/server.pid"
    wait_health "http://127.0.0.1:$PORT/api/health" || { echo "Server failed:"; tail -20 "$RUN/server.log"; exit 1; }
  fi
  status
}

stop() {
  local names=("$@")
  (( ${#names[@]} )) || names=(tunnel server sim)
  for name in "${names[@]}"; do
    if alive "$name"; then kill "$(cat "$RUN/$name.pid")"; fi
    rm -f "$RUN/$name.pid"
  done
}

tunnel() {
  alive server || start
  if ! alive tunnel; then
    setsid nohup "$CLOUDFLARED" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$RUN/tunnel.log" 2>&1 </dev/null &
    echo $! >"$RUN/tunnel.pid"
    for _ in $(seq 60); do
      grep -qoE 'https://[a-z0-9-]+\.trycloudflare\.com' "$RUN/tunnel.log" && break
      sleep 0.5
    done
  fi
  status
}

status() {
  for name in sim server tunnel; do
    if alive "$name"; then echo "$name running"; else echo "$name stopped"; fi
  done
  echo "local  http://127.0.0.1:$PORT/"
  if alive tunnel; then grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$RUN/tunnel.log" | head -1; fi
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  restart) stop server sim; start ;;
  status) status ;;
  tunnel) tunnel ;;
  *) echo "Usage: $0 start|stop|restart|status|tunnel"; exit 2 ;;
esac
