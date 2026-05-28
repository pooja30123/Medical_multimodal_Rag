"""
multimodal_embedder.py — Fuse text and image retrieval results.

Provides a unified interface that queries both ChromaDB (text) and
FAISS (image) stores and merges results by relevance score.
"""

from __future__ import annotations

import logging
from typing import Any

from src.embeddings.image_embedder import embed_text_query as clip_embed_query
from src.embeddings.text_embedder import embed_query as gemini_embed_query
from src.vectorstore.chroma_store import ChromaStore
from src.vectorstore.faiss_store import FAISSStore

logger = logging.getLogger(__name__)


def multimodal_search(
    query: str,
    chroma: ChromaStore,
    faiss: FAISSStore,
    text_k: int = 5,
    image_k: int = 3,
) -> dict[str, Any]:
    """
    Search across both text and image vector stores.

    Parameters
    ----------
    query : str
        User query.
    chroma : ChromaStore
        Text chunk vector store.
    faiss : FAISSStore
        Image embedding vector store.
    text_k : int
        Number of text results.
    image_k : int
        Number of image results.

    Returns
    -------
    dict
        {"text_results": [...], "image_results": [...]}
    """
    # Text retrieval via Gemini embeddings → ChromaDB
    query_vec = gemini_embed_query(query)
    text_results = chroma.query(query_vec, n_results=text_k)

    # Image retrieval via CLIP text encoder → FAISS
    try:
        clip_vec = clip_embed_query(query)
        image_results = faiss.search(clip_vec, k=image_k)
    except Exception as exc:
        logger.warning("Image search failed: %s", exc)
        image_results = []

    logger.info(
        "Multimodal search: %d text + %d image results",
        len(text_results),
        len(image_results),
    )
    return {
        "text_results": text_results,
        "image_results": image_results,
    }
