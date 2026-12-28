# API reference

Generated from the live FastAPI OpenAPI schema (`create_app().openapi()`)
on 2026-12-28. Interactive docs are served by the backend itself at `/docs`
(Swagger UI) and `/redoc`; the machine-readable schema is at `/openapi.json`.

All `/api/*` endpoints except `POST /api/auth/login` require a JWT bearer
token (`Authorization: Bearer <token>`). Admin endpoints additionally
require the `admin` role. Errors use the envelope
`{"error": {"code": ..., "message": ...}}`.

| Method | Path | Summary |
|---|---|---|
| GET | `/api/admin/audit-log` | Get Audit Log |
| GET | `/api/admin/config` | Get Config |
| PUT | `/api/admin/config` | Update Config |
| GET | `/api/admin/role-permissions` | Get Role Permissions |
| PUT | `/api/admin/role-permissions` | Update Role Permissions |
| GET | `/api/admin/schema` | Get Schema |
| GET | `/api/admin/users` | List Users |
| POST | `/api/admin/users` | Create User |
| PATCH | `/api/admin/users/{user_id}` | Update User |
| POST | `/api/analysis/spreadsheet` | Spreadsheet Analysis |
| POST | `/api/auth/login` | Login |
| GET | `/api/auth/me` | Me |
| POST | `/api/chat` | Chat |
| GET | `/api/chat/conversations` | List Conversations |
| GET | `/api/chat/conversations/{conversation_id}/messages` | Conversation Messages |
| POST | `/api/chat/stream` | Chat Stream |
| GET | `/api/documents` | List Documents |
| POST | `/api/documents/query` | Query Documents |
| POST | `/api/documents/upload` | Upload Document |
| DELETE | `/api/documents/{doc_id}` | Remove Document |
| POST | `/api/export` | Export Result |
| POST | `/api/query` | Query |
| GET | `/health` | Health |
| GET | `/ready` | Ready |

## Notes

- `GET /health` — liveness only, no dependency checks.
- `GET /ready` — app DB, business DB, Redis, Qdrant and LLM gateway checks;
  `status: ready` only when all hard dependencies are up, else `degraded`.
- `POST /api/chat/stream` — Server-Sent Events (`status` / `token` / `done`).
  Honest caveat: the workflow is not internally token-streaming; the completed
  answer is chunked into token events after generation (see known_limitations.md).
- `POST /api/export` — CSV / Excel / PDF export of a result table
  (authenticated, bounded rows/columns).
- `POST /api/documents/upload` — multipart upload; ingestion + OCR run
  through the same service layer as `scripts/ingest_real_corpus.py`.
- `GET /api/admin/schema` — schema metadata only (101 tables, sensitive /
  hard-denied flags); never returns business data or secret values.
- `GET|PUT /api/admin/config` — allow-listed model/prompt keys only,
  audited, runtime-effective; credentials are not configurable here.
