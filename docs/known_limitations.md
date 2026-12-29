# Known limitations & honest status

Last updated 2026-12-28 (Phase 8 delivery). Nothing below is hidden in
marketing language; acceptance targets are **not** claimed as met.

## Evaluation is incomplete
- Phase 7 held-out eval: **434/442 scored cases pass (98.19%)** on the
  labelled second pass after Module A fixes. **575 cases remain unrun**
  (database 461, documents 114) plus the concurrency test. The spec §17
  target (≥99%) is therefore **not yet measured**, let alone met.
- Remaining named failures (8): `db_leave_approval_policies_list_ru`,
  `db_leave_approval_steps_fkgroup_users`, `conv_deployment#t4`,
  `conv_ru#t3`, `conv_hybrid#t1`, `conv_clarify#t2`,
  `conv_filter_replace#t2`, `conv_fleet#t3`. Detail: `phase7_report.md` §13.
- Backend routine suite at Module E verification: 97 passed / 25 failed;
  22 failures were live-LLM free-quota (429) failures, 3 env-leak unit
  tests were fixed. Re-run after quota reset to confirm.

## Data caveat
The supplied database is a **test/demo dataset** (owner-confirmed), and the
8 policy PDFs are real company documents used only in gitignored storage.
All accuracy numbers are test-database results, never real-data validation.
Business definitions marked INFERRED-UNAPPROVED in
`business_metadata_draft.md` still await owner approval.

## Product caveats
- **SSE streaming** chunks the completed answer into token events; the
  workflow is not internally token-streaming.
- **Frontend styling** uses hand-written CSS, not Tailwind/shadcn as spec
  §13 envisaged — a documented deviation awaiting owner decision.
- **No real-browser E2E** has been run (not verifiable in the dev VM);
  the owner has not yet visually inspected the frontend.
- No metrics endpoint yet; monitoring is log/audit based.
- Background ingestion/workers (Celery) from spec §16 are not implemented;
  ingestion runs in-request/script. Load/availability targets are undefined
  pending owner agreement; no p50/p95 or cost metrics are claimed.

## Provider caveats
- Free-tier Gemini quota is the practical throughput limit (~340 calls
  observed in one daily window; earlier estimate ~250/day). Google
  reportedly routes `gemini-2.5-flash` to Gemini 3.5 Flash-Lite since
  2026-12-01, so served-model comparability across eval rounds is
  approximate. Default model is now `gemini-3.5-flash-lite`:
  `gemini-2.5-flash` 404s ("no longer available to new users") for new
  API keys, verified 2026-12-28 in GitHub Codespaces. Google may use free-tier prompts for training — use an
  approved/paid key for real company data.
- OpenRouter is failover-only; its free models have proven unreliable
  (404/429), so failover is best-effort, not a guarantee.

## Operational caveats
- The dev VM has twice lost installed services on restart; production
  should use a persistent host with systemd units, not an ephemeral VM.
- Docker configuration is provided but **optional and unverified** as the
  production path; native Linux scripts are the verified route.
- Windows is a development platform (WSL2 for services), not production.
