#!/usr/bin/env bash
# Native Linux installation (production). Docker is NOT required.
# Usage:
#   bash scripts/install_linux.sh --check     # dry-run: report what is present/missing, change nothing
#   bash scripts/install_linux.sh             # app-level install (venv, deps, frontend build, .env template)
#   bash scripts/install_linux.sh --system    # also apt-install MariaDB/PostgreSQL/Redis (Debian/Ubuntu, sudo)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-app}"

check() { # name command
  if command -v "$2" >/dev/null 2>&1; then echo "OK      $1: $($2 --version 2>/dev/null | head -1)"
  else echo "MISSING $1 (command: $2)"; fi
}

if [ "$MODE" = "--check" ]; then
  echo "== Prerequisite check (no changes made) =="
  check "Python 3.12" python3; check "Node.js 24" node; check "npm" npm
  check "MariaDB server" mariadbd; check "MariaDB client" mariadb
  check "PostgreSQL client" psql; check "Redis server" redis-server
  check "Qdrant binary (~/bin/qdrant)" "$HOME/bin/qdrant"
  [ -f "$ROOT/.env" ] && echo "OK      .env present" || echo "MISSING .env (copy .env.example and fill it)"
  [ -x "$ROOT/.venv/bin/python" ] && echo "OK      .venv present" || echo "MISSING .venv"
  [ -f "$ROOT/frontend/dist/index.html" ] && echo "OK      frontend build present" || echo "MISSING frontend build (frontend/dist)"
  exit 0
fi

if [ "$MODE" = "--system" ]; then
  echo "== Installing system packages (Debian/Ubuntu) =="
  sudo apt-get update
  sudo apt-get install -y mariadb-server postgresql redis-server \
    python3 python3-venv python3-pip curl git build-essential
  echo "Node.js 24: install from your distribution or NodeSource, then re-run without --system."
  echo "Qdrant 1.12.5: download the official binary release and place it at ~/bin/qdrant (chmod +x)."
fi

echo "== Python virtual environment =="
[ -x "$ROOT/.venv/bin/python" ] || python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --upgrade pip
"$ROOT/.venv/bin/pip" install -r "$ROOT/backend/requirements.lock.txt"

echo "== Frontend (locked install + production build) =="
(cd "$ROOT/frontend" && npm ci && npm run build)

echo "== Environment file =="
if [ ! -f "$ROOT/.env" ]; then
  cp "$ROOT/.env.example" "$ROOT/.env"; chmod 600 "$ROOT/.env"
  echo "Created .env from template — EDIT IT with real secrets before starting."
else
  echo ".env already exists — left untouched."
fi

mkdir -p "$ROOT/storage/documents" "$ROOT/logs" "$ROOT/backups"
echo
echo "Next:  bash scripts/setup_databases.sh /path/to/business_dump.sql"
echo "Then:  bash scripts/start.sh && bash scripts/status.sh"
