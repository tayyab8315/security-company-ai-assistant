# Phase 8 — Production delivery report

Date: 2026-12-28. Owner instruction: "Phase 8 production delivery shuru kro".
Pushes to private repo `tayyab8315/security-company-ai-assistant`, one per module.
**Acceptance is NOT claimed**: 575/1,018 Phase 7 eval cases + concurrency
remain unrun (see `evaluation_summary.md`, `known_limitations.md`).

## Module 8.1 — Reproducibility (commit 749691d2)
- `backend/requirements.lock.txt`: exact lock from the verified venv
  (Python 3.12.3, `pip freeze`; py-spy profiling tool excluded, noted in file).
  `backend/requirements.txt` was already fully pinned; freeze diff was py-spy only.
- `frontend/package-lock.json` verified: lockfileVersion 3, 227 packages,
  `npm ls --depth=0` clean (React 19.1, Vite 6.4.6, TypeScript 5.8.3).
- `.env.example` completed: all 53 config keys present (verified 1:1 against
  `backend/app/core/config.py` fields programmatically; 0 missing, 0 extra),
  placeholder values only. `.python-version` (3.12), `frontend/.nvmrc` (24.22.1).
- `.gitignore` audit: added backups/, dumps, qdrant_storage/, coverage,
  caches, frontend env files, tsbuildinfo, .DS_Store.

## Module 8.2 — Install & startup (commit a1d97141)
- `scripts/install_linux.sh` (`--check` dry-run, `--system` apt, app-level
  venv + locked deps + `npm ci` + frontend build + `.env` template).
- `scripts/setup_databases.sh` (`--check` dry-run; creates MariaDB DB +
  SELECT-only user, restores dump, PostgreSQL DB/user, Alembic to head
  incl. 0005, idempotent admin seed). **Verified end-to-end** on 2026-12-28
  against a wiped VM state: migrations 0001–0005 applied, 44 role-permission
  rows, admin seeded, business DB restored (101 tables).
- `scripts/start.sh` / `stop.sh` / `status.sh` (pidfile, logs, /health wait,
  per-component status, /ready detail), `scripts/backup.sh`.
- `deploy/nginx.conf.example` (TLS, SSE-safe proxying, upload limit),
  `deploy/security-assistant.service` (systemd).
- Optional `Dockerfile` + `docker-compose.yml` + `.dockerignore`, clearly
  marked optional; compose YAML parses (5 services). Docker itself was not
  available in the dev VM, so the Docker path is **unverified**.
- `scripts/windows_dev.ps1` with honest WSL2 guidance (PowerShell syntax not
  machine-checked — no pwsh in VM).
- All shell scripts pass `bash -n`; shellcheck was not available in the VM.
  `--check` dry-runs of install/setup scripts executed successfully.

## Module 8.3 — Documentation (commit 29b7297f)
`docs/architecture.md`, `docs/api.md` (generated from live OpenAPI schema,
24 routes), `docs/security.md`, `docs/operations.md`, `docs/deployment.md`
(Linux prod, Windows dev/WSL, optional Docker, hardware table),
`docs/backup_recovery.md`, `docs/known_limitations.md`,
`docs/evaluation_summary.md`, and a complete `README.md` overhaul.
All internal doc links verified to exist (0 broken).

## Module 8.4 — Verification
- Frontend production build clean: 83 modules, JS 297.45 kB (gzip 90.95 kB).
- Backend non-live subset A (config/gateway/permissions/validator/rerank/
  routing/spreadsheet/health): **61 passed**.
- Backend subset B (auth/admin/audit/readonly/documents/query):
  **30 passed, 3 failed** — `test_permission_guard_cannot_retrieve_admin_doc`,
  `test_admin_query_end_to_end`, `test_guard_own_leave_balance_scoped`.
  Clean re-run after ingest: same 3 failed, with gateway logs showing
  Gemini HTTP 429 (daily free quota exhausted) -> OpenRouter failover
  HTTP 404. Classified as live-LLM quota failures, not code assertions;
  re-run after the 13:00 PKT quota reset to confirm green.
- Services rebuilt via the new scripts: `/ready` green (app DB up, business
  DB up 101 tables, Redis up, Qdrant 1.12.5 up, Gemini configured).
- Login + chat smoke: login 200, chat 200, route=database,
  "deployed_guards = 1" (correct), 1 engine LLM call.
- Document re-ingest of the 8 policy PDFs: complete, **121 chunks exact**
  (14+10+9+13+13+32+10+20), OCR via tesseract.

## Remaining gaps / owner decisions
1. Finish Phase 7: 575 eval cases + concurrency (~2 daily quota rounds),
   then fix/accept the 8 named failures.
2. Owner frontend inspection + real-browser E2E.
3. Tailwind/shadcn deviation decision.
4. Production host + domain/TLS + paid/approved LLM key for real data.
5. Re-run the 3 subset-B quota failures after quota reset; Docker path verification if wanted.
