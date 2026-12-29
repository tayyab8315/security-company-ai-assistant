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
| Text-to-SQL | `backend/app/text_to_sql/` | Global semantic schema planner (P1), schema linking, dynamic SQL generation, SQLGlot AST validation, SQL semantic verification (P3), self-correction |
| Execution | `backend/app/execution/` | Read-only execution + result verification |
| RAG | `backend/app/rag/`, `backend/app/ingestion/` | OCR ingestion, chunking, hybrid dense+sparse retrieval, weighted RRF, semantic cross-encoder + lexical reranker (P5, `docs/reranker.md`), claim-level grounding + per-claim citations (P6, `docs/claim_grounding.md`) |
| LLM gateway | `backend/app/llm/` | Gemini primary, OpenRouter failover on 429/5xx/timeout only (`docs/gemini_provider.md`) |
| Data | `backend/app/database/` | Business (MariaDB, read-only) + app (PostgreSQL) sessions/models |
| Security | `backend/app/auth/`, `backend/app/monitoring/` | JWT, RBAC, audit log; see `docs/security.md` |
| Frontend | `frontend/src/` | React 19 + TypeScript + Vite; hand-written CSS (Tailwind/shadcn deviation — see `known_limitations.md`) |

## Global semantic schema planner (P1, 2026-12-29)
`backend/app/text_to_sql/planner.py` runs before SQL generation, with
**zero extra LLM calls**. It reasons over the full permission-filtered
catalog (every table the caller's role may access; hard-denied/sensitive
columns never referenced) plus the semantic layer's business concepts
(active guard = `role_id = 3 AND users.status = 1`, deployed, unassigned
shift as an anti-join, the numeric status rule 1/0, `employment_status`
as stage only, never overriding `users.status`) and produces a
structured plan: primary table, join path through the FK graph
(semantically scored — hierarchy bridges preferred over attendance/
access-list/incident bridges and person-reference FKs), required
filters, aggregation/group-by intent (including distinct-people counts
and header-total grain warnings), output hints and a confidence score.
The single existing LLM call then consumes plan + linked schema. When
the planner is not confident (no candidate table, a required table
outside the role's access, unresolved negation, >8 tables) it returns
`usable=False` with a fallback reason and the previous linking-only
path runs unchanged. The plan is exposed on the query outcome
(`semantic_plan`, also inside `plan`) and in `usage`
(`planner_llm_calls: 0`, `planner_usable`, `planner_confidence`).
Tests: `backend/tests/test_semantic_planner.py` (mocked LLM, no quota).

## Multilingual query normalization (P2, 2026-12-29)
`backend/app/normalization.py` is the single layer applied **before**
routing, Text-to-SQL and document retrieval, for English, Roman Urdu,
Urdu script and mixed questions. The original question is always
preserved (display/audit; the answer language follows the user's
dominant language) and a canonical English normalized form feeds the
supervisor's router cues, the P1 planner + schema linking (the engine
normalizes again internally, so direct `/api/query` calls are covered
too) and the document-retrieval query. Deterministic first: script
detection, Unicode/Urdu-digit folding, curated Urdu-script and
Roman-Urdu transliteration dictionaries with spelling variants,
abbreviation expansion, synonym canonicalization, fuzzy spelling
correction against a canonical vocabulary, and number/date
normalization (number words, lakh/crore, Urdu/Roman-Urdu month names,
dd/mm/yyyy -> ISO). An LLM translation runs **only** when deterministic
confidence is low on non-English input (at most one extra call;
quota-safe). The sensitive-demand gate is checked on the original
**and** normalized text in both the supervisor and the engine, so
asking in Urdu/Roman Urdu/mixed script cannot bypass it; a policy
question about the topic still routes to documents. Chat responses
carry `original_question`, `normalized_question` and `normalization`
metadata. Tests: `backend/tests/test_normalization.py` (mocked LLM, no
quota).

## SQL semantic verification (P3, 2026-12-29)
`backend/app/text_to_sql/semantic_verifier.py` runs after the SQLGlot
safety validator and **before execution**, with **zero LLM calls**
(deterministic AST checks; an LLM judge would spend the binding
free-tier quota per query without a stronger oracle than the plan +
confirmed definitions). It verifies the generated SQL means what the
normalized question + P1 plan asked: required filters present with
correct values (equivalent forms accepted — `IN (1)`, `<> 0`,
`>= lo AND < next-month`, `YEAR()+MONTH()`, `NOT EXISTS` anti-joins),
confirmed status semantics (`users.status` 1 = still employed / 0 =
has left, `employment_status` stage only and never overriding it —
`employment_status = 'active'` as a still-employed proxy is rejected
because it excludes probation — numeric status rule 1/0, string
vocabularies like `sites.status = 'open'`, synthetic placeholder
statuses never filtered/grouped), aggregation intent (count vs sum vs
list, `COUNT(DISTINCT ...)` where the planner requires distinct
people, planned metric column, header-total grain repair via a
line-level column), join path matching the plan with no fan-out
duplication (child-table joins under `COUNT`/`SUM`/`AVG`, unplanned
bridge tables), group-by shape (dimension name + aggregate, no id
projections, no zero-count groups unless asked — and then `LEFT JOIN`
+ `COUNT(key)` required), anti-joins for unassigned/not-deployed,
negation handling (`not pending`, `not deployed` never answered with
the positive filter), date/number filters grounded in the normalized
question (no invented thresholds or periods), sensitive columns and
guard row scope per personal-record table. When the planner fell
back, plan-shaped checks are skipped but question-grounded checks
(status, negation, aggregation cue, synthetic status, grounding,
guard scope, fan-out) still run. A mismatch is **never executed**:
specific issues feed the existing bounded self-correction loop
(≤ 2 retries, every attempt re-validated and re-verified); terminal
issues (sensitive columns, un-scopable guard account) deny
immediately; if correction is exhausted the request fails honestly
instead of returning a wrong answer. Outcomes carry
`verification.semantic` and usage `semantic_verifier_llm_calls: 0` /
`semantic_verification_ok`. Tests:
`backend/tests/test_semantic_verifier.py` (mocked LLM, no quota).

## Intelligent conversational context resolver (P4, 2026-12-29)
`backend/app/workflows/context_resolver.py` runs in the LangGraph
context node, before the supervisor, and resolves follow-ups
generally (no per-question hardcoding). It tracks per-conversation
state — subject, document topic, route, intent, active filters by
dimension (a new value in the same dimension replaces, a new
dimension adds), named entities (person/site/customer), time period,
result-set description and the last resolved question as a template
for entity/filter/period/aggregation swaps — persisted in the
LangGraph checkpoint (`conversation_state`, isolated per conversation
and therefore per user; the resolver itself is a pure function with
no global state, and state is rebuilt by replaying history for
conversations that predate it). References are recognised in English,
Roman Urdu and Urdu script ("them / un mein se / wahi / usi site /
pichla mahina / ان میں سے / وہی / اسی"); elliptical questions
("How many are available?"), entity replacement ("the same for Guard
Two"), document follow-ups after hybrid turns, clarification answers
("I mean the guards — …") and countable-record subjects ("vehicle
documents" is a database question, not a policy document) resolve
deterministically with a route hint the supervisor trusts after the
sensitive-demand gate (checked on raw + resolved + normalized text,
so a follow-up cannot smuggle a sensitive demand past it). Topic
switches reset filters/entities instead of carrying stale context.
Clarification is asked only when truly ambiguous: a referential
question with no prior context, a vague request with no subject, or
a pronoun with two equally plausible antecedents. An LLM rewrite is
used only when deterministic resolution is low-confidence (at most
one call, quota-safe; a rewrite introducing a sensitive demand is
rejected). Chat responses carry `context_resolution` audit metadata
(operations, confidence, topic switch). Tests:
`backend/tests/test_context_resolver.py` (mocked LLM, no quota).

## Claim-level grounding and citation verification (P6, 2026-12-29)
`backend/app/rag/grounding.py` runs after response generation for
document and hybrid answers (LangGraph `grounding` node; also in the
documents API's `answer_question`). The draft is split into claims
(sentences/list items/table rows, clauses split for partial support)
and each claim is verified against the permission-filtered retrieved
chunks — plus, for hybrid answers, the verified database summary/rows,
so database facts are never dropped for lacking a document citation.
Deterministic first: hard gates require every number (with unit),
date, named entity and quoted phrase to match the supporting evidence
segment in normalized form (number words, lakh/crore, percent, ISO /
written / dd/mm/yyyy dates), with segment-level association and a
contradiction check (a closely matching segment with a different
number/date or flipped negation rejects the claim even if the value
occurs elsewhere in the chunk), and synonym/stem-aware lexical
coverage of the P2-normalized claim (answer language preserved).
Semantic similarity rescues only borderline claims, reusing a model
retrieval already loaded (P5 cross-encoder, else cached multilingual
embedder) and never overriding hard gates; an LLM judge is off by
default (quota-safe), at most one batched call per answer for
low-confidence claims only. Unsupported claims are dropped and
flagged in the answer language; if none survive, the answer becomes
insufficient-evidence (a verified database summary is never lost).
Supported claims keep page citations mapped per claim (`[n]` markers
plus `citation_index`/`claim_indices` on citation objects); wrong
markers are remapped to the supporting chunk. The extractive fallback
passes through grounded. Per-claim audit metadata rides in chat
`verification.claim_grounding` / documents-API `grounding`, with no
chunk text copied into it. Detail: `docs/claim_grounding.md`. Tests:
`backend/tests/test_claim_grounding.py` (43, synthetic chunks, mocked
semantic scorer/judge, no quota).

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
semantic cross-encoder (ms-marco MiniLM, ~87 MB, gitignored cache) blended
with a lexical scorer, falling back to lexical-only if the model is
unavailable (P5, `docs/reranker.md`). LLM latency/quota, not local compute,
is the practical throughput limit on free-tier keys.
