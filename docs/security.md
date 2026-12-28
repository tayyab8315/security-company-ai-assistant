# Security model

## Authentication & authorization
- JWT bearer tokens (`/api/auth/login`), HS256, expiry from `JWT_EXPIRE_MINUTES`.
- Roles: admin, dispatcher, client, guard (see `backend/app/auth/permissions.py`).
  Role→table-group permissions are stored in PostgreSQL and editable via the
  admin portal (`GET|PUT /api/admin/role-permissions`); mutations are audited.
- Guards are row-scoped to their own records; clients/dispatchers are scoped
  to their permitted table groups. Access **fails closed**: unknown roles,
  missing permissions or validation errors deny rather than allow.

## Sensitive data — hard rules
- Password hashes, passport numbers, bank account numbers, access/refresh/
  push/scan/QR tokens and password-reset tokens are **hard-denied for every
  role, including admin** (catalog BLOCKED policy; pure `*_id` foreign-key
  columns are exempt because they carry no secret value).
- A deterministic sensitive-demand gate denies questions asking for those
  values **before any LLM call**, so the model cannot substitute innocuous
  data for a denied request. Access-denied validation errors are terminal.
- `SELECT *` projections are rejected by the SQL validator (per-column
  checks cannot be bypassed); `COUNT(*)` remains allowed.
- Sensitive values are never sent to an LLM, never written to eval files
  (referenced by table/column spec only), and never committed to git.

## Database safety
- Business DB: dedicated MariaDB user with **SELECT-only** grants
  (verified: INSERT/UPDATE/DELETE denied, ERROR 1142). The application has
  no write path to business data; the security eval snapshots all 101 table
  row counts before/after to prove zero modifications.
- App DB: separate PostgreSQL database/user; Alembic migrations only.
- SQL is generated dynamically, then AST-validated (SQLGlot) for statement
  type, tables, columns and role scope before read-only execution.

## Documents
- Uploads + OCR text live in gitignored `storage/`; company policy PDFs and
  their OCR text are never pushed to GitHub or quoted at length in reports.
- Retrieval filters by document permissions inside the Qdrant query, so
  unauthorized chunks never reach the LLM context. Admin-only documents are
  invisible to other roles (verified in RBAC/security eval categories).

## Secrets & configuration
- All secrets live only in `.env` (chmod 600, gitignored). `.env.example`
  contains placeholders only. Admin seed credentials are written once to
  `.local_admin_credentials.txt` (chmod 600, gitignored).
- Admin model/prompt config (`/api/admin/config`) is allow-listed, audited,
  and cannot read or set credentials.
- Rotate any key that has ever appeared in chat/logs. Note: Google may use
  free-tier Gemini prompts for training — use a paid/approved key for real
  company data.

## Transport & deployment
- Terminate TLS at nginx (`deploy/nginx.conf.example`); keep uvicorn bound
  to localhost. CORS is restricted to the Vite dev origin; production is
  same-origin. Upload size is capped (`DOCUMENT_MAX_SIZE_MB`, nginx
  `client_max_body_size`).

## Verified evidence (interim)
Security eval category **100/100** and RBAC **26/26** after Module A fixes
(second pass, 2026-12-28; see `phase7_report.md` §13). This is interim
evidence on the supplied test database, not a production security audit.
