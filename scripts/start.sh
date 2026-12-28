#!/usr/bin/env bash
# Start services + backend (native, no Docker). Backend serves the built
# frontend itself, so one process is the whole app on APP_PORT (default 8000).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/logs"
bash "$ROOT/scripts/start_services.sh" || true
if [ -f "$ROOT/logs/backend.pid" ] && kill -0 "$(cat "$ROOT/logs/backend.pid")" 2>/dev/null; then
  echo "Backend already running (pid $(cat "$ROOT/logs/backend.pid"))"; exit 0
fi
PORT="$(grep -E '^APP_PORT=' "$ROOT/.env" 2>/dev/null | tail -1 | cut -d= -f2-)"; PORT="${PORT:-8000}"
HOST="$(grep -E '^APP_HOST=' "$ROOT/.env" 2>/dev/null | tail -1 | cut -d= -f2-)"; HOST="${HOST:-127.0.0.1}"
(cd "$ROOT/backend" && nohup "$ROOT/.venv/bin/uvicorn" app.main:app --host "$HOST" --port "$PORT" \
  >> "$ROOT/logs/backend.log" 2>&1 & echo $! > "$ROOT/logs/backend.pid")
echo "Backend starting on http://$HOST:$PORT (pid $(cat "$ROOT/logs/backend.pid"), log: logs/backend.log)"
for i in $(seq 1 30); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "Health OK"; bash "$ROOT/scripts/status.sh"; exit 0; }
  sleep 2
done
echo "WARNING: /health not answering yet — check logs/backend.log"; exit 1
