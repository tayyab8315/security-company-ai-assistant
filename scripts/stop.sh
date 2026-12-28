#!/usr/bin/env bash
# Stop the backend process started by scripts/start.sh.
# Database/cache/vector services are left running (stop them via your OS
# service manager if required: service mariadb stop, etc.).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$ROOT/logs/backend.pid" ]; then
  PID="$(cat "$ROOT/logs/backend.pid")"
  if kill -0 "$PID" 2>/dev/null; then kill "$PID" && echo "Backend stopped (pid $PID)"; else echo "Backend not running (stale pidfile)"; fi
  rm -f "$ROOT/logs/backend.pid"
else
  echo "No pidfile — backend not started via scripts/start.sh"
fi
