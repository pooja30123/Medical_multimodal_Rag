"""
hybrid_retriever.py — Combine BM25 sparse retrieval with dense vector search.

Merges results from both sources, deduplicates, and returns top-k candidates
for the downstream cross-encoder reranker.
"""

from __future__ import annotations

import logging
from typing import Any

from rank_bm25 import BM25Okapi

from src import TOP_K
from src.embeddings.text_embedder import embed_query
from src.vectorstore.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


def _bm25_search(
    query: str,
    corpus: list[str],
    k: int = 10,
) -> list[dict[str, Any]]:
    """
    Sparse retrieval using BM25.

    Parameters
    ----------
    query : str
        User query.
    corpus : list[str]
        All text chunks.
    k : int
        Number of results to return.

    Returns
    -------
    list[dict]
        Each dict: {"text": str, "score": float, "source": "bm25"}
    """
    if not corpus:
        return []

    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
    return [
        {"text": corpus[idx], "score": float(score), "source": "bm25"}
        for idx, score in ranked
        if score > 0
    ]


def _dense_search(
    query: str,
    chroma: ChromaStore,
    k: int = 10,
) -> list[dict[str, Any]]:
    """
    Dense retrieval via Gemini embeddings + ChromaDB.

    Returns
    -------
    list[dict]
        Each dict: {"text": str, "score": float, "source": "dense", "metadata": dict}
    """
    query_vec = embed_query(query)
    hits = chroma.query(query_vec, n_results=k)
    return [
        {
            "text": h["text"],
            "score": 1.0 - h["distance"],  # cosine distance → similarity
            "source": "dense",
            "metadata": h["metadata"],
        }
        for h in hits
    ]


def hybrid_retrieve(
    query: str,
    corpus: list[str],
    chroma: ChromaStore,
    k: int | None = None,
    dense_weight: float = 0.6,
) -> list[str]:
    """
    Hybrid retrieval: merge BM25 + dense results, deduplicate, rank by
    weighted score, return top-k text chunks.

    Parameters
    ----------
    query : str
        User question.
    corpus : list[str]
        Full text-chunk corpus (for BM25).
    chroma : ChromaStore
        Dense vector store.
    k : int | None
        Number of results. Defaults to ``TOP_K``.
    dense_weight : float
        Weight for dense scores in fusion (0–1). BM25 weight = 1 − dense_weight.

    Returns
    -------
    list[str]
        Top-k deduplicated text chunks.
    """
    k = k or TOP_K
    fetch_k = k * 3  # over-fetch before dedup

    sparse_results = _bm25_search(query, corpus, k=fetch_k)
    dense_results = _dense_search(query, chroma, k=fetch_k)

    # ── Normalise scores to 0-1 ────────────────────────────
    for source in [sparse_results, dense_results]:
        if not source:
            continue
        max_s = max(r["score"] for r in source) or 1.0
        for r in source:
            r["norm_score"] = r["score"] / max_s

    # ── Merge into a dict keyed by text ────────────────────
    merged: dict[str, float] = {}
    bm25_weight = 1.0 - dense_weight

    for r in sparse_results:
        text = r["text"]
        merged[text] = merged.get(text, 0.0) + bm25_weight * r.get("norm_score", 0.0)

    for r in dense_results:
        text = r["text"]
        merged[text] = merged.get(text, 0.0) + dense_weight * r.get("norm_score", 0.0)

    # ── Sort and return top-k ──────────────────────────────
    ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)[:k]
    results = [text for text, _ in ranked]

    logger.info(
        "Hybrid retrieve: %d sparse + %d dense → %d merged → %d returned",
        len(sparse_results),
        len(dense_results),
        len(merged),
        len(results),
    )
    return results
