# Operations runbook

## Daily operations
```bash
bash scripts/start.sh      # services + backend, waits for /health
bash scripts/status.sh     # MariaDB/PostgreSQL/Redis/Qdrant + /health + /ready
bash scripts/stop.sh       # stop backend (services keep running)
tail -f logs/backend.log   # backend log
```
Production: use the systemd unit (`deploy/security-assistant.service`) and
nginx (`deploy/nginx.conf.example`) instead of `start.sh`.

## Health & readiness
- `GET /health` — liveness only.
- `GET /ready` — app DB, business DB, Redis, Qdrant, LLM gateway config.
  `ready` only when all hard dependencies are up; otherwise `degraded`
  with per-check detail. Alert on non-200 / `degraded` for >2 minutes.

## Monitoring
- Logs: `logs/backend.log` (uvicorn + app loguru logs); audit events in the
  PostgreSQL audit table, viewable at `GET /api/admin/audit-log`.
- Watch: LLM provider errors (429 = free-tier quota exhausted; resets
  13:00 PKT / 08:00 UTC), `/ready` degradations, disk growth in `storage/`
  and `backups/`, Qdrant collection size.
- No metrics endpoint is exposed yet; use log-based monitoring until one is
  added (known limitation).

## Common incidents
| Symptom | Likely cause | Action |
|---|---|---|
| `/ready` degraded, business_db down | MariaDB stopped / VM restart wiped services | `bash scripts/start_services.sh`; if binaries are gone, `bash scripts/install_linux.sh --system` then `setup_databases.sh` |
| Chat answers degrade to clarification, ~9 s latency | LLM gateway retry storm (quota 429) | Wait for quota reset or switch `LLM_PRIMARY_PROVIDER`; check provider key/billing |
| Document answers empty | Qdrant down or collection missing | Start Qdrant; re-ingest: `.venv/bin/python scripts/ingest_real_corpus.py <pdf-dir>` |
| Login fails for seeded admin | App DB rebuilt without seed | `bash scripts/setup_databases.sh` (seed is idempotent) |
| Frontend 404 on refresh | `frontend/dist` missing | `cd frontend && npm ci && npm run build`, restart backend |
| Embedding model re-download stalls | HuggingFace anonymous rate limits | Retry; the model caches after first success |

## Routine maintenance
- Backups: `bash scripts/backup.sh` on a schedule (cron/systemd timer);
  test restores per `backup_recovery.md`.
- Dependencies: update `backend/requirements.lock.txt` deliberately
  (regenerate from a tested venv), `npm update` + commit `package-lock.json`.
- Rotate JWT secret and provider keys periodically; restart backend after.
- Re-run the eval (`backend/tests/eval/`) after model/prompt changes and
  record results in `phase7_report.md` — never silently change models.
