# Claim-level grounding and citation verification (P6, 2026-12-29)

Page-level citations (Phase 4) and semantic reranking (P5) prove a
relevant chunk was retrieved; they do not prove every sentence of the
generated answer is supported by that chunk. P6 verifies the answer
claim by claim before it ships, for both document answers (chat
workflow `grounding` node and `POST /api/documents/query`) and hybrid
answers.

Implementation: `backend/app/rag/grounding.py`, wired in
`backend/app/workflows/graph.py` (`respond -> grounding -> persist`)
and `backend/app/rag/service.py` (`answer_question`).

## How it works

1. **Claim splitting.** The draft is split into claims: sentences,
   list items and table rows, with semicolon and `, and/but/while`
   clauses split further when both sides stand alone, so a
   partly-supported sentence keeps its supported clause and drops the
   rest. Headings/labels and pure discourse lines are structural, not
   claims, and are kept only when a following claim survives.
2. **Evidence.** Only the permission-filtered chunks retrieval
   returned (permission filtering stays inside Qdrant, unchanged),
   plus — for hybrid answers — the verified database summary, rows
   and columns. Database claims verify against that evidence and are
   never dropped for lacking a document citation; the database
   sub-question supplies subject words a claim restates ("deployed
   guards") for lexical coverage only, never for number checks.
3. **Deterministic verification first.**
   - *Hard gates:* every number (with its unit), date, named entity
     and quoted phrase in the claim must occur in the supporting
     evidence segment after normalization (commas, number words in
     English/Roman Urdu/Urdu script, lakh/crore multipliers, percent,
     fractions; dates in ISO / `1 January 2027` / `January 1, 2027` /
     `01/01/2027` forms all fold to ISO). "14 months" is not
     supported by "14 days".
   - *Segment association:* support is evaluated against sentences /
     lines / 1–3 segment windows inside a chunk, or a union of
     segments from two chunks for multi-part claims (each side must
     contribute at least two uniquely matched tokens or a
     number/date). A single segment that matches the claim closely
     but fails a hard gate *contradicts* it — "Sick leave is 14 days"
     is dropped when the chunk says annual = 14, sick = 7, even
     though 14 occurs in the chunk. Negation/antonym flips
     ("not entitled" vs "entitled") are likewise rejected.
   - *Lexical coverage:* content-token coverage of the
     P2-normalized claim (so Roman Urdu / Urdu-script answers are
     checked in canonical English and keep their answer language),
     synonym- and stem-aware. Coverage ≥ 0.60 supports a claim
     (`CLAIM_GROUNDING_MIN_COVERAGE`); database evidence uses 0.45
     because summaries/rows are structured. A cited chunk that
     supports the claim wins over an uncited one; a wrong `[n]`
     marker is remapped to the chunk that actually supports it.
4. **Semantic rescue, borderline only.** Claims with coverage
   0.35–0.60 (or lower with a very high score) may be rescued by
   semantic similarity reusing a model retrieval already loaded —
   the P5 cross-encoder if it loaded, else the cached multilingual
   embedder (cosine). Grounding never downloads or loads a model of
   its own, and semantic similarity cannot override a hard-gate
   failure or a contradiction (relevance is not entailment). Chunk
   rerank scores are retrieval relevance, not claim support, so they
   are only a tie-breaker between equally supporting chunks.
5. **LLM judge, optional and quota-safe.** Off by default
   (`CLAIM_GROUNDING_LLM_JUDGE_ENABLED=false`). When enabled it runs
   at most once per answer, batched over only the low-confidence
   claims (hard gates passing, deterministic + semantic
   inconclusive, plus contradicted claims), seeing only those claims
   and their candidate evidence segments. Judge failure (e.g. quota)
   drops the claim — never guesses. Usage is reported as
   `claim_grounding_llm_calls`.

## Outcomes

- Supported document claims keep page citations **mapped per claim**:
  the answer carries `[n]` markers on the claims they support, and
  each citation object gains `citation_index` and `claim_indices`
  (existing `document_title`/`section`/`page`/`doc_id` unchanged).
- Unsupported claims are dropped and the omission is flagged in the
  answer language ("Some details could not be verified…").
- If no factual claim survives, the answer becomes the
  insufficient-evidence response (chat) / `insufficient_evidence`
  with `answer: null` (documents API) — except that a verified
  database summary is never lost in a hybrid answer.
- The extractive fallback draft (verified DB summary + first
  passage) is grounded by construction and passes through with its
  citation added.
- Per-claim audit metadata (claim text, status, source, citation
  indices, lexical/semantic scores, reasons, numbers, dates) is
  returned in chat `verification.claim_grounding` and documents-API
  `grounding`. No chunk text is copied into metadata.

Configuration: `CLAIM_GROUNDING_ENABLED` (default true),
`CLAIM_GROUNDING_SEMANTIC_ENABLED` (true),
`CLAIM_GROUNDING_LLM_JUDGE_ENABLED` (false),
`CLAIM_GROUNDING_MIN_COVERAGE` (0.60).

## Evidence (2026-12-29, mocked LLM, no quota spent)

`backend/tests/test_claim_grounding.py`: **43 passed** — synthetic
chunks only (no policy text in fixtures). Covers supported claims and
per-claim citation mapping, citation remapping, multi-chunk claims,
unsupported/invented-entity/negation claims dropped and flagged,
all-unsupported → insufficient evidence, wrong number/unit/percent,
swapped-value association, normalized number/date forms (number
words, lakh, commas, percent, three date formats), wrong dates,
partial support (clause kept/dropped), hybrid database facts kept
without citation and wrong database numbers dropped, Roman Urdu and
Urdu-script answers verified with language preserved, semantic
rescue and its hard-gate limit, LLM judge batching / not-called /
failure behaviour (all mocked), workflow respond→grounding and RAG
service integration.

Regressions: rerank + semantic rerank + normalization + context
resolver + SQL semantic verifier + semantic planner: **195 passed**.
`test_phase5_routing.py` could not run (app/business DB services down
in the VM; connection errors at fixture setup, unrelated to P6) —
its document-route behaviour is covered at unit level by the
workflow grounding tests above.

## Limits (honest)

- Lexical coverage is a proxy for entailment: a heavily paraphrased
  true claim can fall below threshold and be dropped (flagged, not
  silently kept) when no semantic model is loaded and the judge is
  off. The bias is deliberate — dropping is safer than shipping an
  unverified claim — but it can reduce completeness.
- The cross-encoder is a relevance model, not an entailment model;
  it only rescues borderline claims whose numbers/dates/entities
  already match exactly.
- Entity extraction is heuristic (capitalized phrases, acronyms,
  quoted phrases); a lowercased invented name can evade the entity
  gate and must be caught by coverage/semantic checks.
- Claim splitting is sentence/clause based; a single clause mixing a
  supported and an unsupported fact without a conjunction can only
  be kept or dropped as a whole.
- No live-LLM or real-corpus grounding eval was run (free-tier quota
  exhausted at implementation time); that belongs to P7.
