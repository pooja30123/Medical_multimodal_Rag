"""
chunker.py — Split extracted PDF text into overlapping chunks.

Uses LangChain's RecursiveCharacterTextSplitter with configurable
chunk size and overlap from environment variables.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import CHUNK_OVERLAP, CHUNK_SIZE

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Split a long text into overlapping chunks.

    Parameters
    ----------
    text : str
        The full text to split.
    chunk_size : int | None
        Max characters per chunk. Defaults to env ``CHUNK_SIZE``.
    chunk_overlap : int | None
        Overlap between consecutive chunks. Defaults to env ``CHUNK_OVERLAP``.
    metadata : dict | None
        Base metadata to attach to every chunk (source, page, etc.).

    Returns
    -------
    list[dict]
        Each dict: {"text": str, "metadata": dict}
    """
    chunk_size = chunk_size or CHUNK_SIZE
    chunk_overlap = chunk_overlap or CHUNK_OVERLAP
    metadata = metadata or {}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    splits = splitter.split_text(text)
    chunks = []
    for idx, split in enumerate(splits):
        chunks.append(
            {
                "text": split,
                "metadata": {**metadata, "chunk_index": idx},
            }
        )

    logger.info(
        "Chunked %d chars → %d chunks (size=%d, overlap=%d)",
        len(text),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def chunk_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Chunk text from multiple extracted pages.

    Parameters
    ----------
    pages : list[dict]
        Output of ``pdf_loader.extract_text_from_pdf``.

    Returns
    -------
    list[dict]
        Flat list of all chunks with page-level metadata.
    """
    all_chunks: list[dict[str, Any]] = []
    for page in pages:
        page_chunks = chunk_text(
            text=page["text"],
            metadata=page.get("metadata", {}),
        )
        all_chunks.extend(page_chunks)

    logger.info("Total chunks across %d pages: %d", len(pages), len(all_chunks))
    return all_chunks
