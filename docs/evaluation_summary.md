# Evaluation summary

Full detail: [`phase7_report.md`](phase7_report.md) (§12 first pass, §13
fixes + second pass). This page is the honest one-screen version.

## Numbers (2026-12-28, interim)
- Held-out set: 1,018 cases (DB 650, documents 120, security 100,
  conversation turns 58, routing 34, spreadsheet 30, RBAC 26).
- First pass scored: 403/443 pass (90.97%).
- After Module A general fixes, labelled second pass over failed
  categories: **434/442 scored pass (98.19%)**.
  Security 100/100 · RBAC 26/26 · Routing 34/34 · Spreadsheet 30/30 ·
  Database 187 pass / 2 fail (of 650) · Conversations 52/58 ·
  Documents 5 pass / 1 infra_error (of 120).
- **Unrun: 575 cases (DB 461, documents 114) + concurrency test.**
- LLM calls used: 565 (budget file). Model: `gemini-2.5-flash` pinned
  (served model may be rerouted by Google — see `known_limitations.md`).

## What this does and does not prove
It proves the security/RBAC/routing/spreadsheet surfaces and the sampled
database/conversation/document behaviour on the **supplied test database**
and real policy corpus. It does **not** prove the spec §17 ≥99% acceptance
targets, real-data accuracy, load behaviour, or production readiness.
Ground truth came from reference SQL executed on the test DB and
hand-authored document key facts — never from the model under test.
