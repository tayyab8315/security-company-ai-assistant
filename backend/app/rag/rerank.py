"""Local lexical reranker for hybrid RAG results (Module B).

Free/local alternative to a hosted cross-encoder: re-scores the fused
dense+sparse candidates with deterministic lexical evidence — query-term
coverage, exact-phrase hits, title/section matches and numeric-token
matches — on top of the RRF score. No model download, no paid service,
fully unit-testable. A cross-encoder can replace `rerank()` later
behind the same interface.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = {
    "the", "a", "an", "of", "for", "to", "in", "on", "is", "are", "what",
    "how", "many", "much", "does", "do", "kya", "hai", "hain", "kitne",
    "kitna", "mein", "ka", "ki", "ke",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOP and len(t) > 1]


def rerank_score(query: str, result: dict) -> float:
    """Deterministic relevance score; higher is better."""
    q_tokens = _content_tokens(query)
    if not q_tokens:
        return float(result.get("rrf_score") or 0.0)
    text = (result.get("text") or "").lower()
    title = (result.get("title") or "").lower()
    section = (result.get("section") or "").lower()
    text_tokens = set(_tokens(text))

    coverage = sum(1 for t in q_tokens if t in text_tokens) / len(q_tokens)
    title_hits = sum(1 for t in q_tokens if t in title) / len(q_tokens)
    section_hits = sum(1 for t in q_tokens if t in section) / len(q_tokens)
    phrase = 1.0 if " ".join(q_tokens) in text else 0.0
    numeric = [t for t in q_tokens if any(ch.isdigit() for ch in t)]
    numeric_hits = (
        sum(1 for t in numeric if t in text_tokens) / len(numeric)
        if numeric else 0.0
    )
    dense = float(result.get("dense_score") or 0.0)
    rrf = float(result.get("rrf_score") or 0.0)
    # Metadata boost (P5): an explicit "page N" in the question boosts
    # chunks from that page; title/section boosts are above.
    page_boost = 0.0
    page_match = re.search(r"\bpage\s+(\d+)\b", query.lower())
    if page_match and result.get("page") is not None:
        page_boost = 0.30 if int(page_match.group(1)) == result["page"] else 0.0
    return (
        rrf * 10.0
        + coverage * 0.45
        + title_hits * 0.20
        + section_hits * 0.10
        + phrase * 0.25
        + numeric_hits * 0.20
        + max(dense, 0.0) * 0.30
        + page_boost
    )


def rerank(query: str, results: list[dict], top_k: int) -> list[dict]:
    """Return the top_k results re-ordered by rerank_score (stable)."""
    scored = []
    for i, r in enumerate(results):
        item = dict(r)
        item["rerank_score"] = round(rerank_score(query, r), 6)
        scored.append((i, item))
    scored.sort(key=lambda pair: (-pair[1]["rerank_score"], pair[0]))
    return [item for _, item in scored[:top_k]]
