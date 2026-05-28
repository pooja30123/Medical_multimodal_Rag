"""
image_processor.py — Caption medical images using Google Gemini 1.5 Flash (vision).

Uses the new google.genai SDK. Sends each image with a clinical prompt
and returns a structured text description.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image
from tqdm import tqdm

from src import GOOGLE_API_KEY, LLM_MODEL

logger = logging.getLogger(__name__)

client = genai.Client(
    api_key=GOOGLE_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)

CLINICAL_CAPTION_PROMPT = (
    "You are a medical imaging expert. Describe this image in concise "
    "clinical terms. Note any abnormalities, key findings, labels, "
    "charts, tables, or diagnostic information visible. If it is a "
    "graph or table, summarise the data it presents."
)


def caption_image(image_path: str | Path) -> str:
    """
    Generate a clinical caption for a medical image using Gemini vision.

    Parameters
    ----------
    image_path : str | Path
        Path to the image file (PNG/JPEG).

    Returns
    -------
    str
        Clinical description of the image.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        img = Image.open(image_path)
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=[CLINICAL_CAPTION_PROMPT, img],
        )
        caption = (response.text or "").strip()
        logger.info("Captioned %s (%d chars)", image_path.name, len(caption))
        return caption
    except Exception as exc:
        logger.error("Failed to caption %s: %s", image_path, exc)
        return f"[Caption unavailable for {image_path.name}]"


def caption_images_batch(
    image_paths: list[str | Path],
    delay: float = 1.0,
) -> list[dict[str, str]]:
    """
    Caption a batch of images with rate-limiting.

    Parameters
    ----------
    image_paths : list[str | Path]
        List of image file paths.
    delay : float
        Seconds to wait between API calls (free-tier rate limiting).

    Returns
    -------
    list[dict]
        Each dict: {"path": str, "caption": str}
    """
    results: list[dict[str, str]] = []
    for img_path in tqdm(image_paths, desc="Captioning images"):
        caption = caption_image(img_path)
        results.append({"path": str(img_path), "caption": caption})
        time.sleep(delay)  # respect free-tier rate limits
    return results
