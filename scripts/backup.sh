#!/usr/bin/env bash
# Backup app DB, business DB, document storage and Qdrant snapshot info.
# Output: backups/<timestamp>/  (gitignored). .env is NOT copied — back it up
# separately in a secrets manager; see docs/backup_recovery.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
getenv() { grep -E "^$1=" "$ROOT/.env" | tail -1 | cut -d= -f2-; }
STAMP="$(date +%Y%m%d-%H%M%S)"; OUT="$ROOT/backups/$STAMP"; mkdir -p "$OUT"
echo "Backing up to $OUT"
PGPASSWORD="$(getenv APP_DB_PASSWORD)" pg_dump -h "$(getenv APP_DB_HOST)" -p "$(getenv APP_DB_PORT)" \
  -U "$(getenv APP_DB_USER)" "$(getenv APP_DB_NAME)" | gzip > "$OUT/app_db.sql.gz"
# Business DB: dump with an admin account if available; read-only user can
# still SELECT-dump data+schema for the tables it can read.
MYSQL_PWD="$(getenv BUSINESS_DB_PASSWORD)" mariadb-dump -h "$(getenv BUSINESS_DB_HOST)" \
  -P "$(getenv BUSINESS_DB_PORT)" -u "$(getenv BUSINESS_DB_USER)" \
  --single-transaction "$(getenv BUSINESS_DB_NAME)" | gzip > "$OUT/business_db.sql.gz"
tar -czf "$OUT/storage.tar.gz" -C "$ROOT" storage 2>/dev/null || echo "storage/ empty or missing — skipped"
curl -sf -X POST "http://127.0.0.1:6333/collections/$(getenv QDRANT_DOCUMENTS_COLLECTION)/snapshots" \
  > "$OUT/qdrant_snapshot.json" || echo "Qdrant snapshot request failed (is Qdrant up?)"
ls -lh "$OUT"
