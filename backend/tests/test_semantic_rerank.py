"""P5 semantic reranker + retrieval improvement tests.

Deterministic, no model download/network: the cross-encoder scorer is
injected. Covers semantic ordering, lexical fallback (disabled /
scorer failure), query expansion, stale-point dedup, page metadata
boost, and that the Qdrant permission filter is preserved inside both
hybrid legs.
"""
from types import SimpleNamespace

import pytest

from app.rag import semantic_rerank as sr
from app.rag.expansion import expand_query, expansion_terms
from app.rag.rerank import rerank_score
from app.rag.store import _permission_filter, dedup_candidates


def _r(text, rrf=0.02, dense=0.5, title="Policy", section="", doc_id=1,
       chunk_index=0, page=None):
    return {"text": text, "rrf_score": rrf, "dense_score": dense,
            "title": title, "section": section, "doc_id": doc_id,
            "chunk_index": chunk_index, "page": page}


# --- semantic ordering ---------------------------------------------------

def test_semantic_score_reorders_pool():
    weak = _r("general handbook introduction", rrf=0.030, chunk_index=0)
    strong = _r("gratuity is payable per completed year", rrf=0.016,
                chunk_index=1)
    # Fake cross-encoder: strong >> weak regardless of RRF order.
    scorer = lambda q, texts: [5.0 if "gratuity" in t else -5.0
                               for t in texts]
    out = sr.semantic_rerank("gratuity per year", [weak, strong], 2,
                             scorer=scorer)
    assert out[0]["text"] == strong["text"]
    assert out[0]["rerank_mode"] == "semantic"
    assert out[0]["semantic_score"] > 0.99
    assert out[1]["semantic_score"] < 0.01


def test_lexical_evidence_still_counts_in_blend():
    # Equal semantic scores: exact title/numeric evidence wins.
    a = _r("limit is 105000 for the grade", title="Mobile Phone Policy",
           chunk_index=0)
    b = _r("general provisions apply", title="Retirement Policy",
           chunk_index=1)
    scorer = lambda q, texts: [0.0] * len(texts)
    out = sr.semantic_rerank("mobile phone limit 105000", [b, a], 2,
                             scorer=scorer)
    assert out[0]["text"] == a["text"]


def test_top_k_respected():
    results = [_r(f"chunk {i}", chunk_index=i) for i in range(6)]
    scorer = lambda q, texts: [float(-i) for i in range(len(texts))]
    out = sr.semantic_rerank("chunk", results, 3, scorer=scorer)
    assert len(out) == 3


# --- fallback ------------------------------------------------------------

def test_scorer_failure_falls_back_to_lexical():
    def boom(q, texts):
        raise RuntimeError("model exploded")

    weak = _r("general handbook", rrf=0.030, chunk_index=0)
    strong = _r("gratuity rate completed year service", rrf=0.016,
                chunk_index=1)
    out = sr.semantic_rerank("gratuity rate completed year service",
                             [weak, strong], 2, scorer=boom)
    assert out[0]["rerank_mode"] == "lexical_fallback"
    assert out[0]["semantic_score"] is None
    assert out[0]["text"] == strong["text"]


def test_wrong_score_count_falls_back():
    scorer = lambda q, texts: [1.0]  # too few
    out = sr.semantic_rerank("q", [_r("a", chunk_index=0),
                                   _r("b", chunk_index=1)], 2,
                             scorer=scorer)
    assert all(r["rerank_mode"] == "lexical_fallback" for r in out)


def test_disabled_reranker_uses_lexical(monkeypatch):
    sr.reset_scorer()
    monkeypatch.setattr(
        sr, "get_settings",
        lambda: SimpleNamespace(reranker_enabled=False))
    assert sr.get_scorer() is None
    out = sr.semantic_rerank("gratuity", [_r("gratuity text")], 1)
    assert out[0]["rerank_mode"] == "lexical_fallback"
    sr.reset_scorer()


def test_load_failure_is_remembered(monkeypatch):
    sr.reset_scorer()
    calls = {"n": 0}

    def failing_load():
        calls["n"] += 1
        raise OSError("no network")

    monkeypatch.setattr(
        sr, "get_settings",
        lambda: SimpleNamespace(reranker_enabled=True))
    monkeypatch.setattr(sr, "_load_scorer", failing_load)
    assert sr.get_scorer() is None
    assert sr.get_scorer() is None
    assert calls["n"] == 1  # no retry storm per query
    sr.reset_scorer()


def test_empty_pool():
    assert sr.semantic_rerank("q", [], 5, scorer=lambda q, t: []) == []


# --- query expansion -----------------------------------------------------

def test_expansion_adds_domain_synonyms():
    terms = expansion_terms("what is the salary entitlement")
    assert "pay" in terms and "wages" in terms
    assert "eligible" in terms
    expanded = expand_query("salary entitlement")
    assert expanded.startswith("salary entitlement ")
    assert "pay" in expanded.split()


def test_expansion_no_duplicates_or_self_terms():
    terms = expansion_terms("salary pay")
    assert "salary" not in terms and "pay" not in terms
    assert len(terms) == len(set(terms))


def test_expansion_unknown_query_unchanged():
    assert expand_query("zxqw vbnm") == "zxqw vbnm"


# --- dedup stale points --------------------------------------------------

def test_dedup_same_doc_chunk_keeps_highest_rrf():
    a = _r("same chunk text", rrf=0.03, doc_id=1, chunk_index=2)
    stale = _r("same chunk text", rrf=0.01, doc_id=1, chunk_index=2)
    other = _r("different text", rrf=0.02, doc_id=1, chunk_index=3)
    out = dedup_candidates([a, other, stale])
    assert [r["chunk_index"] for r in out] == [2, 3]
    assert out[0]["rrf_score"] == 0.03


def test_dedup_identical_text_across_docs():
    a = _r("identical  text\n here", rrf=0.03, doc_id=1, chunk_index=0)
    b = _r("identical text here", rrf=0.02, doc_id=2, chunk_index=0)
    out = dedup_candidates([a, b])
    assert len(out) == 1 and out[0]["doc_id"] == 1


# --- metadata boost ------------------------------------------------------

def test_page_metadata_boost():
    on_page = _r("some policy text", page=4)
    off_page = _r("some policy text", page=7)
    assert rerank_score("what does page 4 say", on_page) > \
        rerank_score("what does page 4 say", off_page)


# --- permission filter preserved ----------------------------------------

def test_permission_filter_shape():
    flt = _permission_filter(user_id=42, role="guard")
    conditions = {(c.key, c.match.value) for c in flt.should}
    assert conditions == {("owner_id", 42), ("allowed_roles", "guard")}


def test_hybrid_search_filters_both_legs(monkeypatch):
    """Both dense and sparse Qdrant queries carry the permission
    filter; reranking only re-orders what Qdrant returned."""
    from app.rag import store

    captured = []

    class FakeClient:
        def collection_exists(self, name):
            return True

        def query_points(self, **kwargs):
            captured.append(kwargs)
            hit = SimpleNamespace(
                id="p1", score=0.8,
                payload={"doc_id": 1, "chunk_id": 1, "chunk_index": 0,
                         "title": "Gratuity", "section": "", "page": 4,
                         "text": "gratuity 30 days per year"})
            return SimpleNamespace(points=[hit])

    monkeypatch.setattr(
        store, "get_embedder",
        lambda: SimpleNamespace(embed=lambda texts: [[0.1] * 4]))
    # Force lexical fallback: no model load in unit tests.
    monkeypatch.setattr(
        "app.rag.semantic_rerank.get_scorer", lambda: None)

    out = store.hybrid_search(FakeClient(), query="gratuity rate",
                              user_id=7, role="admin", top_k=5)
    assert len(captured) == 2
    assert {c["using"] for c in captured} == {"dense", "sparse"}
    for call in captured:
        conditions = {(c.key, c.match.value)
                      for c in call["query_filter"].should}
        assert conditions == {("owner_id", 7),
                              ("allowed_roles", "admin")}
    assert out and out[0]["doc_id"] == 1 and out[0]["page"] == 4
    assert out[0]["rerank_mode"] == "lexical_fallback"
