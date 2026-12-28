# Deployment

Native Linux is the supported production path. **Docker is optional** and
never mandatory. Windows is supported for development (WSL2 recommended for
the data services); it is not a supported production platform for this stack.

## Linux production (native)
Prerequisites: Ubuntu 24.04 (or similar), Python 3.12, Node.js 24,
MariaDB 10.11, PostgreSQL 16, Redis 7, Qdrant 1.12.5 binary.

```bash
bash scripts/install_linux.sh --check     # dry-run prerequisite report
bash scripts/install_linux.sh --system    # apt packages (Debian/Ubuntu)
bash scripts/install_linux.sh             # venv + locked deps + frontend build + .env
# edit .env with real secrets (chmod 600)
bash scripts/setup_databases.sh /path/to/business_dump.sql
bash scripts/start.sh && bash scripts/status.sh
```
Then put nginx in front (`deploy/nginx.conf.example`, TLS via Let's Encrypt)
and run the backend under systemd (`deploy/security-assistant.service`).
Qdrant: place the official 1.12.5 binary at `~/bin/qdrant` (or adjust
`scripts/start_services.sh`); storage defaults to `~/qdrant_storage`.

First admin login: credentials are generated on first seed into
`.local_admin_credentials.txt` (chmod 600). Change/rotate after first login
by creating a named admin and deactivating the seed account.

## Windows development
```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows_dev.ps1 -Check
powershell -ExecutionPolicy Bypass -File scripts\windows_dev.ps1
```
Run MariaDB/PostgreSQL/Redis/Qdrant inside **WSL2 Ubuntu** using the Linux
scripts above, or use authorized remote services and point `.env` at them.
Honest compatibility note: the backend/frontend develop fine natively on
Windows, but parts of the ML/OCR dependency stack (onnxruntime/fastembed)
and the service daemons are more predictable under WSL2/Linux — production
workers run on Linux.

## Optional Docker
`Dockerfile` + `docker-compose.yml` at the repo root run app + MariaDB +
PostgreSQL + Redis + Qdrant. Build the frontend first
(`cd frontend && npm ci && npm run build`), create `.env` with compose
hostnames (see comments in `docker-compose.yml`), then `docker compose up`.
This path is provided for convenience and is **not** the verified
production path; the native scripts above are.

## Hardware requirements
| Component | Minimum | Recommended | Notes |
|---|---|---|---|
| CPU | 2 vCPU | 4 vCPU | Embedding/OCR are CPU-bound; LLM inference is remote |
| RAM | 4 GB | 8 GB | Embedding model + Qdrant + 3 databases |
| Disk | 10 GB | 25 GB+ | `storage/` documents/OCR, Qdrant vectors, backups |
| GPU | none | none | No local LLM; reranker is lexical, no model download |
| Network | outbound HTTPS | — | Gemini/OpenRouter APIs; HuggingFace once for embedding model |

Storage growth is dominated by uploaded documents + OCR cache and backups;
monitor `storage/` and prune `backups/` on a retention schedule.

## Configuration
Every setting is documented in `.env.example` (53 keys, 1:1 with
`backend/app/core/config.py`). Pin `GEMINI_MODEL` explicitly; see
`known_limitations.md` for the model-reroute caveat.
