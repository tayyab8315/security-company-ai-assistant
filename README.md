# Enterprise Security Company AI Assistant

AI assistant for a security services company: dynamic Text-to-SQL over the
company database, hybrid RAG over company documents, deterministic
spreadsheet analysis, persistent conversation memory, and multilingual
(English / Urdu / Roman Urdu) responses — orchestrated with LangGraph.
Gemini is the primary LLM; OpenRouter is failover-only.

**Specification:** `security_assistant_muse_requirements.md` (owner-supplied,
kept outside this repository).

## Status — honest version

- **Phases 1–6 complete:** database analysis, infrastructure, Text-to-SQL
  engine, document RAG + spreadsheet analysis, LangGraph orchestration,
  React frontend + admin portal.
- **Phase 7 (testing) interim:** second-pass eval **434/442 scored cases
  pass (98.19%)**; **575 of 1,018 cases + concurrency still unrun**.
  The spec ≥99% acceptance target is **not yet measured or claimed**.
  See [`docs/evaluation_summary.md`](docs/evaluation_summary.md) and
  [`docs/phase7_report.md`](docs/phase7_report.md).
- **Phase 8 (production delivery):** dependency locks, environment
  template, native install/startup scripts, reverse-proxy + optional
  Docker config, and the documentation set below.
- Known limitations are listed plainly in
  [`docs/known_limitations.md`](docs/known_limitations.md) — read it before
  quoting any number from this project.

The supplied database is a **test/demo dataset** (owner-confirmed);
results on it are never real-data validation.

## Quick start (native Linux, no Docker required)

```bash
bash scripts/install_linux.sh --check     # prerequisite report (dry-run)
bash scripts/install_linux.sh --system    # MariaDB/PostgreSQL/Redis (Debian/Ubuntu)
bash scripts/install_linux.sh             # venv + locked deps + frontend build + .env
# edit .env with real secrets (never commit it)
bash scripts/setup_databases.sh /path/to/business_dump.sql
bash scripts/start.sh                     # services + backend on :8000
bash scripts/status.sh                    # health/readiness of every component
```

Open http://127.0.0.1:8000 — FastAPI serves the API and the built frontend
from one process. First admin credentials are generated into
`.local_admin_credentials.txt` (chmod 600) by the seed step.

Windows development: `scripts/windows_dev.ps1` (WSL2 recommended for the
data services). Optional Docker: `docker-compose.yml`. Full guide:
[`docs/deployment.md`](docs/deployment.md).

## Run in GitHub Codespaces

No local install needed — the whole stack (MariaDB, PostgreSQL, Redis,
Qdrant, backend, built frontend) runs inside the Codespace.

1. Open this repository on GitHub → green **Code** button →
   **Codespaces** tab → **Create codespace on main**.
2. Wait for setup to finish (`.devcontainer` runs
   `scripts/codespace_setup.sh` automatically; first run takes several
   minutes: packages, locked dependencies, frontend build, databases).
3. When the **port 8000** pop-up appears, click **Open in Browser**
   (or VS Code **Ports** tab → port 8000 → globe icon).
4. Log in as `admin@security-assistant.local`; the generated password is
   in `.local_admin_credentials.txt` in the repo root inside the
   Codespace (gitignored, never committed).

**To get full answers, add three things the repo deliberately does not
contain:**

- **Business data:** drag `a_ashfaque.sql` into the repo root in VS Code
  (it is gitignored), then re-run `bash scripts/codespace_setup.sh`.
- **Company documents:** create a `policy-pdfs/` folder, upload the
  policy PDFs there (gitignored), then re-run the setup script to ingest.
- **LLM key:** add `GEMINI_API_KEY` as a Codespaces secret
  (GitHub → Settings → Codespaces → Secrets → add it for this repo),
  or paste it into `.env` inside the Codespace yourself, then re-run
  the setup script. Never commit a real key.

Honest limits: without the dump, documents, and LLM key, login, the UI,
and the admin portal work, but database/document chat answers are
limited. Codespaces stop when idle; reopening one restarts services and
the backend automatically (`postStartCommand`).

## Documentation

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Components, data stores, design rules, scaling |
| [`docs/api.md`](docs/api.md) | API reference generated from the live OpenAPI schema (24 routes) |
| [`docs/security.md`](docs/security.md) | Auth, RBAC, sensitive-column hard denial, secrets handling |
| [`docs/deployment.md`](docs/deployment.md) | Linux production, Windows dev/WSL, optional Docker, hardware |
| [`docs/operations.md`](docs/operations.md) | Runbook, health checks, monitoring, incidents |
| [`docs/backup_recovery.md`](docs/backup_recovery.md) | Backup script, restore procedure, recovery notes |
| [`docs/evaluation_summary.md`](docs/evaluation_summary.md) | Interim eval numbers, what they do/don't prove |
| [`docs/known_limitations.md`](docs/known_limitations.md) | Unrun eval cases, named failures, caveats, deviations |
| [`docs/phase7_report.md`](docs/phase7_report.md) | Full Phase 7 methodology, failures, fixes, second pass |
| [`docs/gemini_provider.md`](docs/gemini_provider.md) | LLM gateway design, provider failover rules |
| [`docs/reranker.md`](docs/reranker.md) | Local lexical reranker + before/after retrieval evidence |
| [`docs/claim_grounding.md`](docs/claim_grounding.md) | P6 claim-level grounding and per-claim citation verification |
| [`docs/schema_inventory.md`](docs/schema_inventory.md) | 101 tables grouped by business module |
| [`docs/business_metadata_draft.md`](docs/business_metadata_draft.md) | Owner-confirmed rules + inferred definitions awaiting approval |
| Phase reports | `docs/phase1_database_report.md` … `docs/phase6_report.md` |

## Project structure

```text
security-assistant/
  backend/
    app/            # api, auth, core, workflows (LangGraph), llm gateway,
                    # database, schema_catalog, semantic_layer, text_to_sql,
                    # execution, ingestion, rag, analysis, memory, admin,
                    # monitoring
    migrations/     # Alembic (app PostgreSQL only, to 0005)
    tests/          # unit/integration + held-out eval (tests/eval/)
    requirements.txt        # pinned application dependencies
    requirements.lock.txt   # exact lock from the verified venv
  frontend/         # React 19 + TypeScript + Vite (package-lock.json locked)
  scripts/          # install, setup, start/stop/status, backup, seed, ingest
  deploy/           # nginx + systemd examples
  docs/             # architecture/API/security/operations/deployment/…
  Dockerfile, docker-compose.yml   # OPTIONAL — native Linux is supported path
  .env.example      # every config key, placeholder values only
```

## Testing

```bash
cd backend && ../.venv/bin/python -m pytest tests/ -q   # routine suite
cd frontend && npm run build                            # production build
```

Held-out evaluation lives in `backend/tests/eval/` (1,018 cases;
checkpointed runner, quota-aware). Do not re-run scored categories
casually — second passes must be labelled (see `docs/phase7_report.md`).

## Ground rules (from the specification)

- Dynamic Text-to-SQL is primary — no hardcoded question-to-query mapping,
  no mocks/placeholders presented as production, no Oracle 26ai/Select AI.
- Business database access is read-only SELECT only.
- Sensitive columns (passwords, passport numbers, bank details, tokens)
  are hard-denied for every role and never sent to an LLM.
- Company documents/OCR and secrets never enter version control.
- Accuracy targets are measured and reported honestly, never claimed
  without independently validated evidence.

## Repository workflow

Development proceeds module by module; after each module is verified
locally it is pushed to this private repository, so history mirrors the
phased plan.
