"""Qdrant hybrid store (Phase 4).

One collection (`documents`) with a dense vector and a named sparse vector
(IDF modifier). Permission filtering happens INSIDE the Qdrant query:
a chunk is visible only if payload.owner_id == caller id OR the caller's
role is in payload.allowed_roles. Dense and sparse candidate lists are
fused with Reciprocal Rank Fusion (k=60) implemented here.
"""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.core.config import get_settings
from app.rag.embeddings import _sanitize_proxy_env, get_embedder, sparse_encode
from app.rag.expansion import expand_query
from app.rag.semantic_rerank import semantic_rerank

RRF_K = 60
NAMESPACE = uuid.UUID("4c1d2e3f-5a6b-4c7d-8e9f-0a1b2c3d4e5f")


def get_client() -> QdrantClient:
    _sanitize_proxy_env()  # httpx inside qdrant-client chokes on [::1] in NO_PROXY
    return QdrantClient(url=get_settings().qdrant_url, timeout=30)


def collection_name() -> str:
    return get_settings().qdrant_documents_collection


def ensure_collection(client: QdrantClient) -> None:
    name = collection_name()
    if client.collection_exists(name):
        return
    dim = get_embedder().dim
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
        sparse_vectors_config={
            "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False), modifier=Modifier.IDF)
        },
    )


def _permission_filter(user_id: int, role: str) -> Filter:
    return Filter(
        should=[
            FieldCondition(key="owner_id", match=MatchValue(value=user_id)),
            FieldCondition(key="allowed_roles", match=MatchValue(value=role)),
        ]
    )


def index_chunks(client: QdrantClient, *, document: dict, chunks: list[dict]) -> None:
    ensure_collection(client)
    embedder = get_embedder()
    dense_vectors = embedder.embed([c["text"] for c in chunks])
    points = []
    for chunk, dense in zip(chunks, dense_vectors):
        idx, vals = sparse_encode(chunk["text"])
        point_id = str(uuid.uuid5(NAMESPACE, f"{document['id']}:{chunk['chunk_index']}"))
        chunk["point_id"] = point_id
        points.append(
            PointStruct(
                id=point_id,
                vector={"dense": dense, "sparse": SparseVector(indices=idx, values=vals)},
                payload={
                    "doc_id": document["id"],
                    "chunk_id": chunk["db_id"],
                    "chunk_index": chunk["chunk_index"],
                    "title": document["title"],
                    "section": chunk.get("section", ""),
                    "page": chunk.get("page"),
                    "owner_id": document["owner_id"],
                    "allowed_roles": document["allowed_roles"],
                    "text": chunk["text"],
                },
            )
        )
    if points:
        client.upsert(collection_name=collection_name(), points=points)


def delete_document_points(client: QdrantClient, doc_id: int) -> None:
    from qdrant_client.models import FilterSelector

    if not client.collection_exists(collection_name()):
        return
    client.delete(
        collection_name=collection_name(),
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        ),
    )


def dedup_candidates(results: list[dict]) -> list[dict]:
    """Drop stale/duplicate points from the fused pool (P5).

    Re-ingestion can leave several points for the same
    (doc_id, chunk_index), and identical chunk text can appear under
    different point ids. Keep only the highest-RRF copy of each, so
    duplicates never crowd the reranker's top_k. Input must be sorted
    by rrf_score descending; order is preserved.
    """
    import hashlib
    import re

    seen_keys: set = set()
    seen_text: set = set()
    out = []
    for r in results:
        key = (r.get("doc_id"), r.get("chunk_index"))
        text_key = hashlib.md5(
            re.sub(r"\s+", " ", (r.get("text") or "").strip().lower())
            .encode("utf-8")
        ).hexdigest()
        if r.get("chunk_index") is not None and key in seen_keys:
            continue
        if text_key in seen_text:
            continue
        seen_keys.add(key)
        seen_text.add(text_key)
        out.append(r)
    return out


def hybrid_search(
    client: QdrantClient, *, query: str, user_id: int, role: str,
    top_k: int | None = None, candidate_k: int | None = None,
) -> list[dict]:
    """Permission-filtered dense+sparse retrieval fused with weighted RRF.

    `query` is the P2-normalized question. P5: the sparse leg and the
    lexical part of reranking use a synonym-expanded form; the dense
    leg and the cross-encoder use the natural normalized query. The
    permission filter is applied INSIDE both Qdrant queries, unchanged.
    Each result: payload fields + rrf_score + dense_score (or None) +
    rerank_score/semantic_score/rerank_mode.
    """
    settings = get_settings()
    top_k = top_k or settings.rag_top_k
    candidate_k = candidate_k or settings.rag_candidate_k
    if not client.collection_exists(collection_name()):
        return []
    flt = _permission_filter(user_id, role)
    embedder = get_embedder()
    dense_vec = embedder.embed([query])[0]
    expanded = expand_query(query) if settings.rag_expansion_enabled else query
    idx, vals = sparse_encode(expanded)

    dense_hits = client.query_points(
        collection_name=collection_name(), query=dense_vec, using="dense",
        query_filter=flt, limit=candidate_k, with_payload=True,
    ).points
    sparse_hits = client.query_points(
        collection_name=collection_name(),
        query=SparseVector(indices=idx, values=vals), using="sparse",
        query_filter=flt, limit=candidate_k, with_payload=True,
    ).points

    fused: dict[str, dict] = {}
    for rank, hit in enumerate(dense_hits):
        entry = fused.setdefault(hit.id, {"payload": hit.payload, "dense_score": hit.score, "rrf": 0.0})
        entry["rrf"] += settings.rag_dense_weight / (RRF_K + rank + 1)
    for rank, hit in enumerate(sparse_hits):
        entry = fused.setdefault(hit.id, {"payload": hit.payload, "dense_score": None, "rrf": 0.0})
        entry["rrf"] += settings.rag_sparse_weight / (RRF_K + rank + 1)

    results = []
    for point_id, entry in fused.items():
        payload = entry["payload"] or {}
        results.append({
            "point_id": point_id,
            "doc_id": payload.get("doc_id"),
            "chunk_id": payload.get("chunk_id"),
            "chunk_index": payload.get("chunk_index"),
            "title": payload.get("title"),
            "section": payload.get("section", ""),
            "page": payload.get("page"),
            "text": payload.get("text", ""),
            "rrf_score": round(entry["rrf"], 6),
            "dense_score": entry["dense_score"],
        })
    results.sort(key=lambda r: r["rrf_score"], reverse=True)
    results = dedup_candidates(results)
    # Semantic cross-encoder reranking over the fused candidate pool,
    # blended with lexical evidence; lexical fallback if the model is
    # unavailable (P5, supersedes Module B ordering).
    return semantic_rerank(query, results, top_k, lexical_query=expanded)
