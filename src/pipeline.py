"""
pipeline.py — Main orchestrator for the Medical Multimodal RAG system.

Provides two high-level functions:
  • ingest_pdf()  — full ingestion: text + images → embeddings → stores
  • answer_query() — retrieval + reranking + generation
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src import PROCESSED_DIR, TOP_K
from src.embeddings.image_embedder import embed_images_batch
from src.embeddings.text_embedder import embed_texts
from src.generation.llm_chain import generate_answer
from src.ingestion.chunker import chunk_pages
from src.ingestion.image_processor import caption_images_batch
from src.ingestion.pdf_loader import extract_images_from_pdf, extract_text_from_pdf
from src.retrieval.hybrid_retriever import hybrid_retrieve
from src.retrieval.reranker import rerank
from src.vectorstore.chroma_store import ChromaStore
from src.vectorstore.faiss_store import FAISSStore

logger = logging.getLogger(__name__)

# ── Singleton stores (initialised once) ────────────────────
_chroma: ChromaStore | None = None
_faiss: FAISSStore | None = None


def get_chroma() -> ChromaStore:
    global _chroma
    if _chroma is None:
        _chroma = ChromaStore()
    return _chroma


def get_faiss() -> FAISSStore:
    global _faiss
    if _faiss is None:
        _faiss = FAISSStore()
    return _faiss


# ═══════════════════════════════════════════════════════════
#  INGEST
# ═══════════════════════════════════════════════════════════


def ingest_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """
    Full ingestion pipeline for a single PDF.

    Steps
    -----
    1. Extract text pages
    2. Chunk text
    3. Embed chunks → upsert into ChromaDB
    4. Extract images
    5. Caption images via Gemini vision
    6. Embed images via CLIP → store in FAISS

    Parameters
    ----------
    pdf_path : str | Path
        Path to the medical PDF.

    Returns
    -------
    dict
        Summary: chunks_stored, images_captioned, corpus, captions
    """
    pdf_path = Path(pdf_path)
    logger.info("═══ Ingesting: %s ═══", pdf_path.name)

    # 1. Text extraction
    pages = extract_text_from_pdf(pdf_path)
    logger.info("  ✓ Extracted %d text pages", len(pages))

    # 2. Chunking
    chunks = chunk_pages(pages)
    chunk_texts = [c["text"] for c in chunks]
    chunk_metas = [c["metadata"] for c in chunks]
    logger.info("  ✓ Created %d text chunks", len(chunk_texts))

    # 3. Embed + store text
    chroma = get_chroma()
    if chunk_texts:
        embeddings = embed_texts(chunk_texts)
        prefix = pdf_path.stem.replace(" ", "_")
        chroma.upsert_chunks(
            chunk_texts, embeddings, chunk_metas, id_prefix=prefix
        )
        logger.info("  ✓ Stored %d text embeddings in ChromaDB", len(embeddings))

    # 4. Image extraction
    images = extract_images_from_pdf(pdf_path, output_dir=PROCESSED_DIR)
    logger.info("  ✓ Extracted %d images", len(images))

    # 5. Caption images
    captions: list[dict[str, str]] = []
    if images:
        image_paths = [img["path"] for img in images]
        captions = caption_images_batch(image_paths)
        logger.info("  ✓ Captioned %d images", len(captions))

    # 6. Embed + store images
    faiss_store = get_faiss()
    if images:
        image_paths_str = [str(img["path"]) for img in images]
        img_embeddings = embed_images_batch(image_paths_str)
        img_metas = [
            {
                "path": str(img["path"]),
                "page": img["page"],
                "caption": cap.get("caption", ""),
            }
            for img, cap in zip(images, captions)
        ]
        faiss_store.build_index(img_embeddings, img_metas)
        logger.info("  ✓ Stored %d image embeddings in FAISS", len(img_metas))

    result = {
        "chunks_stored": len(chunk_texts),
        "images_captioned": len(captions),
        "corpus": chunk_texts,
        "captions": [c.get("caption", "") for c in captions],
    }
    logger.info("═══ Ingestion complete: %s ═══", pdf_path.name)
    return result


# ═══════════════════════════════════════════════════════════
#  QUERY
# ═══════════════════════════════════════════════════════════


def answer_query(
    query: str,
    corpus: list[str],
    captions: list[str] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """
    Answer a clinical question using the full RAG pipeline.

    Steps
    -----
    1. Hybrid retrieve candidates (BM25 + dense)
    2. Cross-encoder reranking
    3. Build prompt with context
    4. Generate answer via Gemini

    Parameters
    ----------
    query : str
        The user's clinical question.
    corpus : list[str]
        All ingested text chunks (for BM25).
    captions : list[str] | None
        Image captions to include as context.
    top_k : int | None
        Number of reranked results. Defaults to ``TOP_K``.

    Returns
    -------
    dict
        {"answer": str, "sources": list[str]}
    """
    top_k = top_k or TOP_K
    chroma = get_chroma()

    # 1. Hybrid retrieval
    candidates = hybrid_retrieve(query, corpus, chroma, k=top_k * 2)
    logger.info("  ✓ Retrieved %d candidates", len(candidates))

    # 2. Rerank
    reranked = rerank(query, candidates, top_k=top_k)
    logger.info("  ✓ Reranked → top %d", len(reranked))

    # 3–4. Generate answer
    answer = generate_answer(query, reranked, captions)

    return {
        "answer": answer,
        "sources": reranked,
    }
