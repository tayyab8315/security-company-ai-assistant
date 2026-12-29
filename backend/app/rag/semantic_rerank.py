"""Semantic cross-encoder reranker (P5), free/local, graceful fallback.

Default model: Xenova/ms-marco-MiniLM-L-6-v2 via fastembed (ONNX, the
same runtime as the dense embedder — no torch). Measured on this VM
2026-12-29: ~87 MB download into the gitignored model cache, ~267 MB
total process RSS while scoring, ~0.2 s to rerank 30 candidates.
BGE-M3-class rerankers (2.3 GB+) remain infeasible here.

The cross-encoder score (sigmoid-squashed) is blended with the
deterministic lexical score (Module B) so exact-term / title / numeric
evidence still counts; neither signal alone decides. If the model is
disabled, missing, or fails to load/score for any reason, reranking
falls back to the lexical reranker and records `rerank_mode` on every
result — retrieval never breaks because of the reranker. A load
failure is remembered for the process so a missing model does not add
a download attempt to every query.

Permission filtering is untouched: this module only re-orders the
already permission-filtered candidate pool from Qdrant.
"""
from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Callable, Protocol

from app.core.config import PROJECT_ROOT, get_settings
from app.rag.rerank import rerank as lexical_rerank
from app.rag.rerank import rerank_score

logger = logging.getLogger(__name__)

# Blend weights: semantic dominates, lexical keeps exact evidence.
SEMANTIC_WEIGHT = 0.65
LEXICAL_WEIGHT = 0.35
# Lexical scores land roughly in [0, 1.5]; normalize before blending.
_LEXICAL_SCALE = 1.5
# Cross-encoder input cap (chars of chunk text); chunks target 800.
_MAX_TEXT_CHARS = 1600


class Scorer(Protocol):
    def __call__(self, query: str, texts: list[str]) -> list[float]: ...


_lock = threading.Lock()
_scorer: Scorer | None = None
_load_failed = False


def _load_scorer() -> Scorer:
    """Load the fastembed cross-encoder (lazy, once per process)."""
    from app.rag.embeddings import _sanitize_proxy_env

    _sanitize_proxy_env()  # httpx chokes on [::1] in NO_PROXY (see embeddings)
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    settings = get_settings()
    cache_dir = Path(settings.reranker_cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = TextCrossEncoder(
        model_name=settings.reranker_model, cache_dir=str(cache_dir),
        threads=2,
    )

    def score(query: str, texts: list[str]) -> list[float]:
        # Small batch: fastembed's default (64 long chunks) ballooned
        # RSS past 2 GB on this VM in the P5 eval; 8 keeps memory flat.
        return [float(s) for s in model.rerank(query, texts, batch_size=8)]

    return score


def get_scorer() -> Scorer | None:
    """The process-wide scorer, or None when disabled/unavailable."""
    global _scorer, _load_failed
    if not get_settings().reranker_enabled:
        return None
    if _scorer is not None:
        return _scorer
    if _load_failed:
        return None
    with _lock:
        if _scorer is not None:
            return _scorer
        if _load_failed:
            return None
        try:
            _scorer = _load_scorer()
        except Exception:  # noqa: BLE001 - fallback is the design
            logger.warning("semantic reranker unavailable; "
                           "falling back to lexical reranker",
                           exc_info=True)
            _load_failed = True
            return None
    return _scorer


def reset_scorer() -> None:
    """Test hook: forget the cached scorer / failure state."""
    global _scorer, _load_failed
    with _lock:
        _scorer = None
        _load_failed = False


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def semantic_rerank(
    query: str,
    results: list[dict],
    top_k: int,
    *,
    lexical_query: str | None = None,
    scorer: Scorer | None = None,
) -> list[dict]:
    """Re-order permission-filtered candidates.

    `query` is the natural normalized question (cross-encoder input);
    `lexical_query` may carry expansion terms for lexical scoring.
    `scorer` is injectable for tests. Any scorer failure falls back to
    the lexical reranker over the same pool.
    """
    if not results:
        return []
    lex_q = lexical_query or query
    active = scorer if scorer is not None else get_scorer()
    if active is None:
        out = lexical_rerank(lex_q, results, top_k)
        for item in out:
            item["rerank_mode"] = "lexical_fallback"
            item["semantic_score"] = None
        return out
    try:
        texts = [
            (f"{r.get('title') or ''}. {r.get('section') or ''}. "
             f"{r.get('text') or ''}")[:_MAX_TEXT_CHARS]
            for r in results
        ]
        raw_scores = active(query, texts)
        if len(raw_scores) != len(results):
            raise ValueError("scorer returned wrong number of scores")
    except Exception:  # noqa: BLE001 - fallback is the design
        logger.warning("semantic reranker scoring failed; "
                       "falling back to lexical reranker", exc_info=True)
        out = lexical_rerank(lex_q, results, top_k)
        for item in out:
            item["rerank_mode"] = "lexical_fallback"
            item["semantic_score"] = None
        return out

    scored = []
    for i, (r, raw) in enumerate(zip(results, raw_scores)):
        item = dict(r)
        semantic = _sigmoid(float(raw))
        lexical = min(max(rerank_score(lex_q, r), 0.0) / _LEXICAL_SCALE, 1.0)
        item["semantic_score"] = round(semantic, 6)
        item["rerank_score"] = round(
            SEMANTIC_WEIGHT * semantic + LEXICAL_WEIGHT * lexical, 6
        )
        item["rerank_mode"] = "semantic"
        scored.append((i, item))
    scored.sort(key=lambda pair: (-pair[1]["rerank_score"], pair[0]))
    return [item for _, item in scored[:top_k]]
