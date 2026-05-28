"""
reranker.py — Cross-encoder reranking using ms-marco-MiniLM.

Takes candidate chunks from hybrid retrieval and reranks them
using a fine-tuned cross-encoder for higher precision.
"""

from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_model: CrossEncoder | None = None
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _load_model() -> CrossEncoder:
    """Lazy-load the cross-encoder (cached after first call)."""
    global _model
    if _model is None:
        logger.info("Loading cross-encoder: %s", MODEL_NAME)
        _model = CrossEncoder(MODEL_NAME, max_length=512)
    return _model


def rerank(
    query: str,
    documents: list[str],
    top_k: int = 3,
) -> list[str]:
    """
    Rerank candidate documents using a cross-encoder.

    Parameters
    ----------
    query : str
        User question.
    documents : list[str]
        Candidate text chunks from hybrid retrieval.
    top_k : int
        Number of top documents to return.

    Returns
    -------
    list[str]
        Reranked top-k chunks (highest relevance first).
    """
    if not documents:
        return []

    model = _load_model()
    pairs = [(query, doc) for doc in documents]
    scores = model.predict(pairs)

    # Sort by score descending
    ranked = sorted(
        zip(documents, scores), key=lambda x: x[1], reverse=True
    )

    results = [doc for doc, _ in ranked[:top_k]]
    logger.info(
        "Reranked %d candidates → returning top %d",
        len(documents),
        len(results),
    )
    return results
