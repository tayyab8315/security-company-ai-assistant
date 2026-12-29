#!/usr/bin/env bash
# Create databases/users, restore the business dump, run migrations, seed admin.
# Usage:
#   bash scripts/setup_databases.sh --check            # dry-run: show plan, change nothing
#   bash scripts/setup_databases.sh /path/to/dump.sql  # full setup (idempotent where safe)
# Reads connection settings from .env. Secrets are never echoed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] || { echo "ERROR: $ROOT/.env missing (cp .env.example .env and fill it)"; exit 1; }
getenv() { grep -E "^$1=" "$ROOT/.env" | tail -1 | cut -d= -f2-; }
BDB_NAME="$(getenv BUSINESS_DB_NAME)"; BDB_USER="$(getenv BUSINESS_DB_USER)"; BDB_PASS="$(getenv BUSINESS_DB_PASSWORD)"
ADB_NAME="$(getenv APP_DB_NAME)"; ADB_USER="$(getenv APP_DB_USER)"; ADB_PASS="$(getenv APP_DB_PASSWORD)"

if [ "${1:-}" = "--check" ]; then
  echo "Would: create MariaDB database '$BDB_NAME' + READ-ONLY user '$BDB_USER' (SELECT only)"
  echo "Would: restore business dump (argument 1) into '$BDB_NAME' if given"
  echo "Would: create PostgreSQL database '$ADB_NAME' + user '$ADB_USER'"
  echo "Would: run Alembic migrations to head, then scripts/seed_admin.py"
  exit 0
fi

echo "== MariaDB: database + read-only user =="
sudo mariadb <<SQL
CREATE DATABASE IF NOT EXISTS \`$BDB_NAME\`;
CREATE USER IF NOT EXISTS '$BDB_USER'@'127.0.0.1' IDENTIFIED BY '$BDB_PASS';
CREATE USER IF NOT EXISTS '$BDB_USER'@'localhost' IDENTIFIED BY '$BDB_PASS';
GRANT SELECT ON \`$BDB_NAME\`.* TO '$BDB_USER'@'127.0.0.1';
GRANT SELECT ON \`$BDB_NAME\`.* TO '$BDB_USER'@'localhost';
FLUSH PRIVILEGES;
SQL

if [ -n "${1:-}" ]; then
  echo "== Restoring business dump: $1 =="
  echo "Recreating business database '$BDB_NAME' first (idempotent re-runs;"
  echo "this DB holds the test dump, restored fresh from the dump file)."
  sudo mariadb <<SQL
DROP DATABASE IF EXISTS \`$BDB_NAME\`;
CREATE DATABASE \`$BDB_NAME\`;
GRANT SELECT ON \`$BDB_NAME\`.* TO '$BDB_USER'@'127.0.0.1';
GRANT SELECT ON \`$BDB_NAME\`.* TO '$BDB_USER'@'localhost';
FLUSH PRIVILEGES;
SQL
  sudo mariadb "$BDB_NAME" < "$1"
else
  echo "No dump path given — skipping business DB restore."
fi

echo "== PostgreSQL: database + user =="
# Run as the postgres user via root (sudo runuser), NOT `sudo -u postgres`:
# GitHub Codespaces sudoers only allows sudo to root, so `sudo -u postgres`
# hangs on a password prompt there. `sudo runuser -u postgres --` works in
# Codespaces and on ordinary Linux alike.
as_postgres() { sudo runuser -u postgres -- "$@"; }
as_postgres psql -tc "SELECT 1 FROM pg_roles WHERE rolname='$ADB_USER'" | grep -q 1 \
  || as_postgres psql -c "CREATE USER $ADB_USER WITH PASSWORD '$ADB_PASS';"
as_postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='$ADB_NAME'" | grep -q 1 \
  || as_postgres createdb -O "$ADB_USER" "$ADB_NAME"

echo "== Migrations (to head, incl. 0005 admin settings) =="
(cd "$ROOT/backend" && "$ROOT/.venv/bin/alembic" upgrade head)

echo "== Seed admin + role permissions (idempotent) =="
"$ROOT/.venv/bin/python" "$ROOT/scripts/seed_admin.py"
echo "Admin credentials (first run only): $ROOT/.local_admin_credentials.txt (chmod 600, never commit)"
echo "Optional document ingest: $ROOT/.venv/bin/python $ROOT/scripts/ingest_real_corpus.py /path/to/policy-pdfs"
