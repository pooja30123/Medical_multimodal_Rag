"""
faiss_store.py — FAISS index for CLIP image embeddings.

Stores 512-dim vectors with associated metadata (image path, page, caption).
Persists index to disk alongside a pickled metadata file.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src import FAISS_INDEX_PATH, FAISS_META_PATH

logger = logging.getLogger(__name__)


class FAISSStore:
    """Manages a flat L2 FAISS index for CLIP image vectors."""

    def __init__(
        self,
        dim: int = 512,
        index_path: str | None = None,
        meta_path: str | None = None,
    ) -> None:
        self.dim = dim
        self.index_path = Path(index_path or FAISS_INDEX_PATH)
        self.meta_path = Path(meta_path or FAISS_META_PATH)
        self.metadatas: list[dict[str, Any]] = []

        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, "rb") as f:
                self.metadatas = pickle.load(f)
            logger.info(
                "Loaded FAISS index (%d vectors) from %s",
                self.index.ntotal,
                self.index_path,
            )
        else:
            self.index = faiss.IndexFlatIP(dim)  # Inner-product (cosine on normed vecs)
            logger.info("Created new FAISS index (dim=%d)", dim)

    # ── Write ──────────────────────────────────────────────

    def build_index(
        self,
        embeddings: np.ndarray,
        metadatas: list[dict[str, Any]],
    ) -> None:
        """
        Build (or rebuild) the FAISS index from scratch.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape (N, 512) — L2-normalised CLIP vectors.
        metadatas : list[dict]
            One metadata dict per image (path, page, caption, …).
        """
        if embeddings.shape[1] != self.dim:
            raise ValueError(
                f"Expected dim={self.dim}, got {embeddings.shape[1]}"
            )

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings.astype(np.float32))
        self.metadatas = metadatas
        self._persist()
        logger.info("Built FAISS index with %d vectors", self.index.ntotal)

    def add(
        self,
        embeddings: np.ndarray,
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add new vectors to an existing index."""
        self.index.add(embeddings.astype(np.float32))
        self.metadatas.extend(metadatas)
        self._persist()

    # ── Read ───────────────────────────────────────────────

    def search(
        self,
        query_vec: list[float] | np.ndarray,
        k: int = 3,
    ) -> list[dict[str, Any]]:
        """
        Search for the k closest images to a query vector.

        Returns list of dicts with keys: metadata, score.
        """
        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty — returning no results.")
            return []

        q = np.array([query_vec], dtype=np.float32)
        scores, indices = self.index.search(q, min(k, self.index.ntotal))

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(
                {
                    "metadata": self.metadatas[idx],
                    "score": float(score),
                }
            )
        return results

    # ── Persistence ────────────────────────────────────────

    def _persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadatas, f)

    def count(self) -> int:
        return self.index.ntotal
