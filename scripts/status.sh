#!/usr/bin/env bash
# Health/status of every component. Exit 0 only if backend /ready is green.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="$(grep -E '^APP_PORT=' "$ROOT/.env" 2>/dev/null | tail -1 | cut -d= -f2-)"; PORT="${PORT:-8000}"
mysqladmin status >/dev/null 2>&1 && echo "MariaDB:    up" || echo "MariaDB:    DOWN"
pg_lsclusters 2>/dev/null | grep -q online && echo "PostgreSQL: up" || echo "PostgreSQL: DOWN"
redis-cli ping 2>/dev/null | grep -q PONG && echo "Redis:      up" || echo "Redis:      DOWN"
curl -sf http://127.0.0.1:6333/healthz >/dev/null 2>&1 && echo "Qdrant:     up" || echo "Qdrant:     DOWN"
echo "Backend /health: $(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || echo unreachable)"
echo "Backend /ready:  $(curl -s "http://127.0.0.1:$PORT/ready" 2>/dev/null || echo unreachable)"
curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1
