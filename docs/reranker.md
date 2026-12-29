# Document RAG reranker (Module B + P5 semantic reranker)

## P5 design (2026-12-29)

Semantic cross-encoder reranking, free/local, on top of the Module B
lexical reranker:

- **Model**: `Xenova/ms-marco-MiniLM-L-6-v2` via fastembed (ONNX, same
  runtime as the dense embedder; no torch, no paid service).
  `backend/app/rag/semantic_rerank.py`, lazy-loaded once per process,
  model files cached in `storage/model_cache/` (gitignored, never
  committed). Measured on this VM: ~87 MB download, ~328 MB process
  RSS scoring 50 long chunks, ~2.0 s for 50 candidates (batch_size=8;
  fastembed's default batch of 64 ballooned RSS past 2 GB in eval and
  must not be used). BGE-M3-class rerankers (~2.3 GB+) remain
  infeasible on this VM.
- **Blend**: `0.65 * sigmoid(cross-encoder) + 0.35 * lexical/1.5`, so
  exact-term, title/section, phrase, numeric and explicit "page N"
  metadata evidence still counts. Results carry `rerank_score`,
  `semantic_score` and `rerank_mode` (`semantic` /
  `lexical_fallback`); page-level citations are unchanged.
- **Graceful fallback**: model disabled (`RERANKER_ENABLED=false`),
  missing, or failing to load/score → lexical reranker over the same
  pool. A load failure is remembered for the process (no per-query
  download retry). Retrieval never breaks because of the reranker.
- **Query expansion** (`backend/app/rag/expansion.py`): general domain
  synonym groups applied to the P2-normalized query; feeds the sparse
  leg and lexical scoring. Dense embedding and cross-encoder keep the
  natural normalized query. No per-question hardcoding.
- **Retrieval**: candidate pool 30 → 50 per leg, weighted RRF
  (dense 1.0, sparse 0.85; configurable), stale/duplicate points
  deduped by `(doc_id, chunk_index)` and identical chunk text before
  reranking. The permission filter stays INSIDE both Qdrant queries,
  unchanged; reranking only re-orders the permitted pool.

## Before/after retrieval evidence (P5, 2026-12-29, real corpus, no quota)

Corpus rebuilt locally from the 8 policy PDFs (121 chunks, ingestion
parsers + OCR cache; Qdrant was down and app-DB auth failing, so the
sparse leg is a local TF-IDF approximation of Qdrant's IDF leg — the
dense embedder, chunking, expansion, fusion, dedup and both rerankers
are the production code). All 120 `cases_docs.jsonl` cases
(expected_doc_id / expected_page / key_facts), query = P2-normalized
form for every variant. Aggregates only; no policy text reproduced.

| Variant | hit@1 | hit@3 | hit@5 | page@5 | key-fact@5 | MRR |
|---|---|---|---|---|---|---|
| Before: lexical rerank, pool 30, equal RRF | 115/120 | 119/120 | 120/120 | 108/120 | 113/120 | 0.976 |
| RRF only (no rerank), pool 30 | 109/120 | 117/120 | 120/120 | 107/120 | 111/120 | 0.947 |
| **After P5: semantic+lexical, pool 50, expansion, weighted RRF, dedup** | **119/120** | 119/120 | 120/120 | 108/120 | **115/120** | **0.994** |
| Ablation: P5 without expansion | 117/120 | 119/120 | 120/120 | 108/120 | 115/120 | 0.984 |
| Ablation: P5 with equal fusion weights | 119/120 | 119/120 | 120/120 | 108/120 | 115/120 | 0.994 |
| Ablation: semantic, pool 30, no expansion | 117/120 | 119/120 | 120/120 | 108/120 | 114/120 | 0.984 |

Reading: hit@5 was already saturated; P5's gain is ranking quality —
hit@1 115→119, MRR 0.976→0.994, key-fact presence in top-5 113→115.
Expansion contributes +2 hit@1; pool 30→50 contributes the rest;
fusion weights are neutral on this corpus (kept configurable).
page@5 is unchanged (108/120) — page-level precision is P6 territory.
Unit tests: `backend/tests/test_semantic_rerank.py` (16) +
`backend/tests/test_rerank.py` (3).

## Module B history (2026-12-28, real corpus, admin role)

Expected document in top-5 (doc ids only; no policy text reproduced):

| Query topic | Expected | RRF-only top-5 | Reranked top-5 |
|---|---|---|---|
| gratuity eligibility | 1 | 1,1,1,1,1 | 1,1,4,1,1 |
| mobile phone / SIM | 2 | 2,2,2,2,2 | 2,2,2,2,2 |
| hiring authority matrix | 3 | 6,4,6,8,6 | 6,3,6,6,6 |
| retirement age | 4 | 4,4,4,4,1 | 4,4,4,1,4 |
| salary disbursement | 5 | 5,5,5,8,5 | 5,5,5,5,8 |
| gate passes | 6 | 6,6,6,6,6 | 6,6,6,6,6 |
| capability building | 7 | 7,7,7,7,7 | 7,7,7,7,7 |
| separation / final settlement | 8 | 8,8,4,8,8 | 8,8,8,8,8 |
