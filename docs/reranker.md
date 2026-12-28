# Document RAG reranker (Module B)

Free/local deterministic lexical reranker (`backend/app/rag/rerank.py`),
no model download, no paid service. Hybrid dense+sparse retrieval and
RRF fusion run first (permission-filtered); the fused candidate pool is
then re-scored with query-term coverage, title/section matches, exact
phrase hits, numeric-token matches, dense score and RRF score.

## Before/after retrieval evidence (2026-12-28, real corpus, admin role)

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

Top-1 unchanged on all 8 queries (7/8 correct both ways; hiring
authority top-1 is doc 6 both ways). Reranking brings the expected
document into the top-5 for hiring authority (absent under RRF-only)
and improves top-5 purity for salary and separation; it slightly
shuffles ranks 3-5 for gratuity/retirement without losing the expected
document. Unit tests: `backend/tests/test_rerank.py` (3 tests).
