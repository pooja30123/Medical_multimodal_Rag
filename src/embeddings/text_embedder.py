"""
text_embedder.py — Embed text chunks via Google Gemini embedding-001.

Uses the new google.genai SDK (replaces deprecated google.generativeai).
Batches requests and returns dense vectors for ChromaDB upsert.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from google import genai
from google.genai import types

from src import EMBEDDING_MODEL, GOOGLE_API_KEY

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 3072

client = genai.Client(
    api_key=GOOGLE_API_KEY,
    http_options=types.HttpOptions(api_version="v1"),
)

BATCH_SIZE = 100  # Gemini embed API batch limit


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """
    Embed a list of text strings using Gemini embedding-001.

    Parameters
    ----------
    texts : list[str]
        Texts to embed.
    task_type : str
        ``"RETRIEVAL_DOCUMENT"`` for indexing,
        ``"RETRIEVAL_QUERY"`` for query-time embedding.

    Returns
    -------
    list[list[float]]
        One embedding vector per input text.
    """
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=cast(Any, batch),
                config=types.EmbedContentConfig(task_type=task_type),
            )
            embeddings = result.embeddings or []
            for emb in embeddings:
                values = emb.values or []
                all_embeddings.append(cast(list[float], values))
        except Exception as exc:
            logger.error("Embedding batch starting at %d failed: %s", start, exc)
            # Fallback: pad with zero vectors so indices stay aligned
            all_embeddings.extend([[0.0] * EMBEDDING_DIM] * len(batch))

    logger.info("Embedded %d texts → %d vectors", len(texts), len(all_embeddings))
    return all_embeddings


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string for retrieval.

    Parameters
    ----------
    query : str
        The user's search query.

    Returns
    -------
    list[float]
        768-dimensional embedding vector.
    """
    try:
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=cast(Any, query),
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        embeddings = result.embeddings or []
        if not embeddings:
            raise ValueError("Gemini returned no query embeddings")

        values = embeddings[0].values or []
        return cast(list[float], values)
    except Exception as exc:
        logger.error("Failed to embed query: %s", exc)
        raise
