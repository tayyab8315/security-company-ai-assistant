"""Reranker unit tests — deterministic, no model/network."""
from app.rag.rerank import rerank, rerank_score


def _r(text, rrf, dense=0.5, title="Policy", section=""):
    return {"text": text, "rrf_score": rrf, "dense_score": dense,
            "title": title, "section": section}


def test_exact_phrase_and_coverage_beat_higher_rrf():
    query = "gratuity rate completed year service"
    weak = _r("general employee handbook introduction", rrf=0.030)
    strong = _r("gratuity rate for every completed year of service is 30 days",
                rrf=0.016)
    out = rerank(query, [weak, strong], top_k=2)
    assert out[0] is not weak
    assert out[0]["rerank_score"] > out[1]["rerank_score"]


def test_title_match_boosts():
    a = _r("some text about leave", 0.02, title="Retirement Policy")
    b = _r("some text about leave", 0.02, title="Mobile Phone Policy")
    assert rerank_score("retirement age", a) > rerank_score("retirement age", b)


def test_top_k_and_stability():
    results = [_r(f"chunk {i}", 0.02) for i in range(5)]
    out = rerank("chunk", results, top_k=3)
    assert len(out) == 3
    assert [r["text"] for r in out] == ["chunk 0", "chunk 1", "chunk 2"]
