#!/usr/bin/env bash
# GitHub Codespaces setup + start for the Security Company AI Assistant.
# Idempotent: safe to re-run (e.g. after uploading a_ashfaque.sql).
#   bash scripts/codespace_setup.sh              # full setup + start
#   bash scripts/codespace_setup.sh --start-only # services + backend only
# No Docker required. Secrets are generated locally, never printed,
# and never committed (.env / credentials file are gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-full}"
QDRANT_VERSION="1.12.5"
mkdir -p "$ROOT/logs" "$ROOT/storage/documents" "$ROOT/backups" \
         "$ROOT/bin" "$ROOT/qdrant_storage"

rand_secret() { openssl rand -hex 24; }

# ---------------------------------------------------------------- .env ----
if [ ! -f "$ROOT/.env" ]; then
  echo "== Creating .env with locally generated random secrets =="
  cp "$ROOT/.env.example" "$ROOT/.env"
  python3 - "$ROOT/.env" "$(rand_secret)" "$(rand_secret)" "$(rand_secret)" <<'PY'
import re, sys
path, jwt, bdb, adb = sys.argv[1:5]
text = open(path).read()
def set_key(text, key, value):
    return re.sub(rf"^{key}=.*$", f"{key}={value}", text, flags=re.M)
text = set_key(text, "APP_HOST", "0.0.0.0")
text = set_key(text, "JWT_SECRET", jwt)
text = set_key(text, "BUSINESS_DB_PASSWORD", bdb)
text = set_key(text, "APP_DB_PASSWORD", adb)
text = set_key(text, "GEMINI_API_KEY", "")
text = set_key(text, "OPENROUTER_API_KEY", "")
open(path, "w").write(text)
PY
  chmod 600 "$ROOT/.env"
fi
# If Faisal added GEMINI_API_KEY as a Codespaces secret, it arrives as an
# environment variable; copy it into .env only if .env has none. Never echo it.
if [ -n "${GEMINI_API_KEY:-}" ] && ! grep -qE '^GEMINI_API_KEY=.+' "$ROOT/.env"; then
  python3 - "$ROOT/.env" <<'PY'
import os, re, sys
path = sys.argv[1]
text = open(path).read()
text = re.sub(r"^GEMINI_API_KEY=.*$",
              "GEMINI_API_KEY=" + os.environ["GEMINI_API_KEY"],
              text, flags=re.M)
open(path, "w").write(text)
PY
  echo "GEMINI_API_KEY taken from Codespaces secret (value not shown)."
fi

start_services() {
  echo "== Starting MariaDB / PostgreSQL / Redis / Qdrant =="
  sudo service mariadb start >/dev/null 2>&1 || sudo mysqld_safe --skip-grant-tables=0 >/dev/null 2>&1 &
  sudo service postgresql start >/dev/null 2>&1 || sudo pg_ctlcluster 16 main start >/dev/null 2>&1 || true
  redis-cli ping >/dev/null 2>&1 || redis-server --daemonize yes >/dev/null 2>&1 || true
  if ! curl -sf http://127.0.0.1:6333/healthz >/dev/null 2>&1; then
    (cd "$ROOT/qdrant_storage" && \
     QDRANT__STORAGE__STORAGE_PATH="$ROOT/qdrant_storage" \
     nohup "$ROOT/bin/qdrant" > "$ROOT/logs/qdrant.log" 2>&1 &)
  fi
  for i in $(seq 1 30); do
    if mysqladmin ping >/dev/null 2>&1 && pg_isready -q \
       && redis-cli ping >/dev/null 2>&1 \
       && curl -sf http://127.0.0.1:6333/healthz >/dev/null 2>&1; then
      echo "All services up."; return 0
    fi
    sleep 2
  done
  echo "WARNING: some services did not come up in time; check logs/."
}

start_backend() {
  if [ -f "$ROOT/logs/backend.pid" ] && kill -0 "$(cat "$ROOT/logs/backend.pid")" 2>/dev/null; then
    kill "$(cat "$ROOT/logs/backend.pid")" 2>/dev/null || true
    sleep 2
  fi
  echo "== Starting backend on 0.0.0.0:8000 (serves API + built frontend) =="
  (cd "$ROOT/backend" && nohup "$ROOT/.venv/bin/uvicorn" app.main:app \
     --host 0.0.0.0 --port 8000 >> "$ROOT/logs/backend.log" 2>&1 & \
     echo $! > "$ROOT/logs/backend.pid")
  for i in $(seq 1 45); do
    if curl -sf http://127.0.0.1:8000/ready >/dev/null 2>&1; then
      echo "Backend /ready OK."; return 0
    fi
    sleep 2
  done
  echo "WARNING: /ready not green yet — see logs/backend.log (app may still be loading)."
  curl -s http://127.0.0.1:8000/ready || true; echo
}

print_instructions() {
  echo
  echo "================================================================"
  echo " Security Assistant is running in this Codespace."
  echo " Open the forwarded port 8000: VS Code 'Ports' tab -> port 8000"
  echo " -> click the globe icon (or the pop-up 'Open in Browser')."
  echo " Login user : admin@security-assistant.local"
  echo " Login pass : see .local_admin_credentials.txt in the repo root"
  echo "              (gitignored; generated on first seed, shown nowhere else)"
  echo " Chat answers need an LLM key: add GEMINI_API_KEY as a"
  echo " Codespaces secret (GitHub Settings -> Codespaces -> Secrets)"
  echo " or paste it into .env yourself, then re-run this script."
  echo " Without a_ashfaque.sql / policy PDFs / LLM key, login, UI and"
  echo " admin work, but database/document answers are limited."
  echo "================================================================"
}

if [ "$MODE" = "--start-only" ]; then
  start_services
  start_backend
  print_instructions
  exit 0
fi

# ------------------------------------------------------------ packages ----
if ! command -v mariadbd >/dev/null 2>&1 || ! command -v psql >/dev/null 2>&1 \
   || ! command -v redis-server >/dev/null 2>&1 \
   || ! command -v tesseract >/dev/null 2>&1 \
   || ! command -v pdftoppm >/dev/null 2>&1; then
  echo "== Installing MariaDB / PostgreSQL / Redis / Tesseract / poppler (apt) =="
  # Codespaces images ship a yarn apt source whose signing key is missing,
  # which makes apt-get update fail ("repository is not signed"). We don't
  # need yarn, so drop that source if present (idempotent).
  if [ -f /etc/apt/sources.list.d/yarn.list ]; then
    echo "Removing broken yarn apt source (missing signing key; yarn not needed)."
    sudo rm -f /etc/apt/sources.list.d/yarn.list
  fi
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    mariadb-server postgresql redis-server tesseract-ocr poppler-utils curl unzip
  # OCR needs BOTH tesseract and pdftoppm (poppler-utils); without pdftoppm
  # scanned PDFs register as needs_ocr with 0 chunks (found 2026-12-28).
fi

if [ ! -x "$ROOT/bin/qdrant" ]; then
  echo "== Downloading Qdrant $QDRANT_VERSION binary =="
  curl -fsSL -o /tmp/qdrant.tar.gz \
    "https://github.com/qdrant/qdrant/releases/download/v${QDRANT_VERSION}/qdrant-x86_64-unknown-linux-gnu.tar.gz"
  tar -xzf /tmp/qdrant.tar.gz -C "$ROOT/bin"
  chmod +x "$ROOT/bin/qdrant"
fi

# ------------------------------------------------------------- app deps ---
echo "== Python venv + locked backend dependencies =="
[ -x "$ROOT/.venv/bin/python" ] || python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q -r "$ROOT/backend/requirements.lock.txt"

echo "== Frontend install + production build =="
cd "$ROOT/frontend"
[ -d node_modules ] || npm ci --no-audit --no-fund
npm run build
cd "$ROOT"

# -------------------------------------------------------------- databases -
start_services

DUMP=""
[ -f "$ROOT/a_ashfaque.sql" ] && DUMP="$ROOT/a_ashfaque.sql"
[ -z "$DUMP" ] && [ -f "$HOME/a_ashfaque.sql" ] && DUMP="$HOME/a_ashfaque.sql"
if [ -n "$DUMP" ]; then
  echo "== Setting up databases (restoring $DUMP) =="
  bash "$ROOT/scripts/setup_databases.sh" "$DUMP"
else
  echo "== Setting up databases (no business dump found) =="
  bash "$ROOT/scripts/setup_databases.sh"
  echo "----------------------------------------------------------------"
  echo "NOTICE: a_ashfaque.sql is NOT in this repository (privacy: it is"
  echo "the company test database dump). Database questions will have"
  echo "no data until you upload it: drag a_ashfaque.sql into the repo"
  echo "root in VS Code, then re-run:  bash scripts/codespace_setup.sh"
  echo "It is gitignored, so it will not be committed accidentally."
  echo "----------------------------------------------------------------"
fi

if [ -d "$ROOT/policy-pdfs" ]; then
  echo "== Ingesting policy PDFs from policy-pdfs/ =="
  if ! command -v tesseract >/dev/null 2>&1 || ! command -v pdftoppm >/dev/null 2>&1; then
    echo "WARNING: tesseract/pdftoppm missing — scanned PDFs will register"
    echo "as needs_ocr with 0 chunks. Install tesseract-ocr + poppler-utils."
  fi
  "$ROOT/.venv/bin/python" "$ROOT/scripts/ingest_real_corpus.py" "$ROOT/policy-pdfs" || \
    echo "Ingest reported an issue; document answers may be limited."
fi

start_backend
print_instructions
