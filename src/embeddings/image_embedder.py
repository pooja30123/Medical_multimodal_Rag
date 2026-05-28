"""
image_embedder.py — Embed medical images via CLIP (openai/clip-vit-base-patch32).

Produces 512-dimensional vectors stored in FAISS for image-based retrieval.
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from src import CLIP_MODEL

logger = logging.getLogger(__name__)

# ── Lazy-loaded global model ──────────────────────────────
_model: CLIPModel | None = None
_processor: CLIPProcessor | None = None


def _load_clip() -> tuple[CLIPModel, CLIPProcessor]:
    """Load CLIP model and processor (cached after first call)."""
    global _model, _processor
    if _model is None:
        logger.info("Loading CLIP model: %s", CLIP_MODEL)
        _model = CLIPModel.from_pretrained(CLIP_MODEL)
        _processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    return _model, _processor


def embed_image(image_path: str | Path) -> list[float]:
    """
    Embed a single image using CLIP.

    Parameters
    ----------
    image_path : str | Path
        Path to image file.

    Returns
    -------
    list[float]
        512-dimensional feature vector.
    """
    model, processor = _load_clip()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        features = model.get_image_features(**inputs)

    # L2-normalise for cosine similarity in FAISS
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()


def embed_images_batch(image_paths: Sequence[str | Path]) -> np.ndarray:
    """
    Embed a batch of images.

    Parameters
    ----------
    image_paths : list[str | Path]
        Paths to image files.

    Returns
    -------
    np.ndarray
        Shape (N, 512) — one row per image.
    """
    vectors: list[list[float]] = []
    for path in tqdm(image_paths, desc="Embedding images (CLIP)"):
        try:
            vec = embed_image(path)
            vectors.append(vec)
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)
            vectors.append([0.0] * 512)

    arr = np.array(vectors, dtype=np.float32)
    logger.info("Embedded %d images → shape %s", len(image_paths), arr.shape)
    return arr


def embed_text_query(query: str) -> list[float]:
    """
    Embed a text query using CLIP's text encoder (for image search).

    Parameters
    ----------
    query : str
        Natural-language query.

    Returns
    -------
    list[float]
        512-dimensional vector in CLIP space.
    """
    model, processor = _load_clip()
    inputs = processor(text=[query], return_tensors="pt", padding=True)

    with torch.no_grad():
        features = model.get_text_features(**inputs)

    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()
