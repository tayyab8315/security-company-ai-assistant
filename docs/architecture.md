# Architecture

## Overview
One FastAPI process serves the REST/SSE API **and** the built React frontend
(`frontend/dist`), so production is a single port (8000) behind an optional
reverse proxy. Native Linux is the supported production path; Docker is
optional (see `deployment.md`).

```
Browser ──HTTPS──> nginx (optional) ──> FastAPI (uvicorn, :8000)
                                          ├─ LangGraph workflow (supervisor)
                                          │    ├─ Text-to-SQL engine ──> MariaDB (business, READ-ONLY)
                                          │    ├─ Document RAG ────────> Qdrant + storage/
                                          │    ├─ Spreadsheet analysis (deterministic)
                                          │    └─ Hybrid / general / clarification
                                          ├─ LLM gateway ──> Gemini (primary) / OpenRouter (failover)
                                          ├─ PostgreSQL (app DB: users, RBAC, audit,
                                          │              conversations, admin settings,
                                          │              LangGraph checkpoints)
                                          └─ Redis (cache)
```

## Components
| Area | Location | Notes |
|---|---|---|
| API routes | `backend/app/api/`, `backend/app/auth/` | Chat, query, documents, analysis, admin, exports, auth |
| Orchestration | `backend/app/workflows/` | LangGraph graph: context → supervisor → db/doc/hybrid/general/clarify → verification → respond → persist |
| Text-to-SQL | `backend/app/text_to_sql/` | Schema linking, planning, dynamic SQL generation, SQLGlot AST validation, self-correction |
| Execution | `backend/app/execution/` | Read-only execution + result verification |
| RAG | `backend/app/rag/`, `backend/app/ingestion/` | OCR ingestion, chunking, hybrid dense+sparse retrieval, RRF, lexical reranker (`docs/reranker.md`), citations |
| LLM gateway | `backend/app/llm/` | Gemini primary, OpenRouter failover on 429/5xx/timeout only (`docs/gemini_provider.md`) |
| Data | `backend/app/database/` | Business (MariaDB, read-only) + app (PostgreSQL) sessions/models |
| Security | `backend/app/auth/`, `backend/app/monitoring/` | JWT, RBAC, audit log; see `docs/security.md` |
| Frontend | `frontend/src/` | React 19 + TypeScript + Vite; hand-written CSS (Tailwind/shadcn deviation — see `known_limitations.md`) |

## Key design rules (spec-mandated)
- **Dynamic Text-to-SQL is primary** for database questions — no hardcoded
  question→query mapping, no mocks/placeholders, no Oracle 26ai/Select AI.
- Business database access is **read-only SELECT** via a dedicated MariaDB
  user; the SQL validator additionally rejects writes, star projections and
  hard-denied columns before execution.
- Sensitive columns (passwords, passport numbers, bank accounts, tokens) are
  denied for **every** role including admin and are never sent to an LLM.
- Document retrieval is permission-filtered inside the vector query;
  answers are grounded with citations.
- Conversation memory persists in PostgreSQL (LangGraph checkpointer,
  initialised at startup to avoid a first-request deadlock).

## Data stores
| Store | Contents | Backup |
|---|---|---|
| MariaDB `a_ashfaque_dev` | Supplied business database copy (101 tables; test/demo dataset) | `scripts/backup.sh` |
| PostgreSQL `security_assistant_app` | Users, role permissions, audit log, documents metadata, conversations, admin settings | `scripts/backup.sh` |
| Qdrant `documents` collection | Document chunk vectors + permission payloads | Snapshot API (see `backup_recovery.md`) |
| `storage/` | Uploaded documents + OCR cache (company-internal, gitignored) | `scripts/backup.sh` |
| Redis | Cache only — safe to flush | n/a |

## Scaling notes
The backend is stateless apart from the stores above; run multiple uvicorn
workers/instances behind nginx for horizontal scaling. Embedding runs
locally (multilingual MiniLM via fastembed/ONNX); the reranker is a local
lexical scorer with no model download. LLM latency/quota, not local compute,
is the practical throughput limit on free-tier keys.
