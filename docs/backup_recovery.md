# Backup & recovery

## What to back up
| Asset | Method | Script |
|---|---|---|
| App DB (PostgreSQL) | `pg_dump` | `scripts/backup.sh` → `backups/<ts>/app_db.sql.gz` |
| Business DB (MariaDB) | `mariadb-dump --single-transaction` | `scripts/backup.sh` → `business_db.sql.gz` |
| Documents + OCR (`storage/`) | tar.gz | `scripts/backup.sh` → `storage.tar.gz` |
| Qdrant vectors | Snapshot API | `scripts/backup.sh` → `qdrant_snapshot.json` (snapshot stored by Qdrant) |
| `.env` secrets | **Secrets manager only** — never in git or plain backups | manual |
| Code + docs | GitHub private repo | per-module pushes |

Run `bash scripts/backup.sh` on a schedule (cron/systemd timer), copy
`backups/` off-host, and keep a retention policy (e.g. 7 daily, 4 weekly).
A backup that has never been restored is a hope, not a backup — test
restores quarterly on a scratch host.

## Restore procedure (fresh Linux host)
1. `bash scripts/install_linux.sh --system && bash scripts/install_linux.sh`
2. Recreate `.env` from the secrets manager (or `.env.example` + new secrets;
   rotating `JWT_SECRET` invalidates existing tokens — acceptable).
3. Business DB: `bash scripts/setup_databases.sh backups/<ts>/business_db.sql`
   (gunzip first if needed). This also recreates the read-only user,
   app DB, migrations and admin seed.
4. App DB data: `gunzip -c backups/<ts>/app_db.sql.gz | psql -h 127.0.0.1 -U secapp_app security_assistant_app`
   (restore into the migrated schema; resolve conflicts by restoring into a
   fresh database and repointing `APP_DB_NAME` if needed).
5. Documents: `tar -xzf backups/<ts>/storage.tar.gz` at the project root.
6. Qdrant: either restore the snapshot via the Qdrant snapshot API, or
   simply re-ingest: `.venv/bin/python scripts/ingest_real_corpus.py <pdf-dir>`
   (deterministic: 8 policy PDFs → 121 chunks on the reference corpus).
7. Verify: `bash scripts/start.sh && bash scripts/status.sh` — `/ready`
   must be green; log in and run one database question and one document
   question as smoke tests.

## Recovery notes
- Redis is cache-only: no restore needed.
- If only the VM/host died but the workspace survived (observed twice in
  development), services may need reinstall while data files persist:
  `install_linux.sh --system`, then `setup_databases.sh` with the original
  dump, then re-ingest documents.
- The original supplied database file and policy PDFs are owner-held
  source material outside this repo; keep independent copies.
