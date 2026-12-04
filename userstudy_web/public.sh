#!/usr/bin/env bash
# Run the study server and expose it through a Cloudflare quick tunnel.
#   ./public.sh start    start both, print the public URL
#   ./public.sh stop     stop both
#   ./public.sh status   show the current URL if running
#   ./public.sh restart-server   reload server.py code, keep the tunnel and its URL
#   ./public.sh redirect         point the GitHub Pages link (tools/redirect.sh) at the current URL
# The public URL changes on every start. GENERATOR_URL is passed through to server.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RUN="$ROOT/run"
PORT="${PORT:-8791}"
CLOUDFLARED="${CLOUDFLARED:-/shared/dhyeonk/tools/cloudflared/cloudflared}"

alive() { [[ -f "$RUN/$1.pid" ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

url() { grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$RUN/tunnel.log" 2>/dev/null | head -1; }

start() {
  if alive server || alive tunnel; then
    echo "Already running. Use: $0 stop"; status; exit 1
  fi
  mkdir -p "$RUN"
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

start_server() {
  setsid nohup python3 "$ROOT/server.py" --host 127.0.0.1 --port "$PORT" \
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
  for name in tunnel server; do
    if alive "$name"; then kill "$(cat "$RUN/$name.pid")"; fi
    rm -f "$RUN/$name.pid"
  done
}

status() {
  if alive server && alive tunnel; then echo "running  $(url)"; else echo "stopped"; fi
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  restart-server) restart_server ;;
  redirect) redirect ;;
  *) echo "Usage: $0 start|stop|status|restart-server|redirect"; exit 2 ;;
esac
