"""
chroma_store.py — ChromaDB wrapper for text-chunk vector storage.

Persists to ``data/vectorstore/chroma`` and supports upsert + query.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from src import CHROMA_PERSIST_DIR
from src.embeddings.text_embedder import EMBEDDING_DIM

logger = logging.getLogger(__name__)


class ChromaStore:
    """Thin wrapper around a ChromaDB collection for medical text chunks."""

    def __init__(
        self,
        collection_name: str = "medical_reports",
        persist_dir: str | None = None,
    ) -> None:
        persist_dir = persist_dir or CHROMA_PERSIST_DIR
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._ensure_embedding_dim()
        logger.info(
            "ChromaDB collection '%s' ready (%d items)",
            self._collection_name,
            self._collection.count(),
        )

    def _create_collection(self) -> None:
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _ensure_embedding_dim(self) -> None:
        if self._collection.count() == 0:
            return

        sample = self._collection.peek(1).get("embeddings")
        if sample is None or len(sample) == 0:
            return

        existing_dim = len(sample[0])
        if existing_dim == EMBEDDING_DIM:
            return

        logger.warning(
            "Chroma collection '%s' has dim=%d but current embeddings use dim=%d; resetting collection.",
            self._collection_name,
            existing_dim,
            EMBEDDING_DIM,
        )
        self._client.delete_collection(self._collection_name)
        self._create_collection()

    # ── Write ──────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]] | None = None,
        id_prefix: str = "chunk",
    ) -> int:
        """
        Upsert text chunks with their embeddings into ChromaDB.

        Returns the number of items in the collection after upsert.
        """
        ids = [f"{id_prefix}_{i}" for i in range(len(chunks))]
        metadatas = metadatas or [{} for _ in chunks]

        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        count = self._collection.count()
        logger.info("Upserted %d chunks → collection now has %d", len(chunks), count)
        return count

    # ── Read ───────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the closest text chunks for a query embedding.

        Returns a list of dicts with keys: text, metadata, distance.
        """
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({"text": doc, "metadata": meta, "distance": dist})

        return hits

    # ── Utilities ──────────────────────────────────────────

    def count(self) -> int:
        """Return the number of items in the collection."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete all items in the collection."""
        self._client.delete_collection(self._collection_name)
        self._create_collection()
        logger.info("ChromaDB collection reset.")
