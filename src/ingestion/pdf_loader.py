"""
pdf_loader.py — Extract text and images from medical PDF documents.

Uses PyMuPDF (fitz) for fast, accurate extraction of both
page-level text and embedded raster images.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Text extraction ────────────────────────────────────────


def extract_text_from_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """
    Extract text from every page of a PDF.

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF file.

    Returns
    -------
    list[dict]
        Each dict contains:
          - page  : int   (0-indexed page number)
          - text  : str   (raw page text)
          - metadata : dict (source file, page number)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[dict[str, Any]] = []
    try:
        doc = fitz.open(str(pdf_path))
        for page_num in tqdm(range(len(doc)), desc="Extracting text"):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages.append(
                    {
                        "page": page_num,
                        "text": text.strip(),
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_num,
                            "total_pages": len(doc),
                        },
                    }
                )
        doc.close()
        logger.info("Extracted text from %d pages of %s", len(pages), pdf_path.name)
    except Exception as exc:
        logger.error("Failed to extract text from %s: %s", pdf_path, exc)
        raise

    return pages


# ── Image extraction ───────────────────────────────────────


def extract_images_from_pdf(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
    min_width: int = 100,
    min_height: int = 100,
) -> list[dict[str, Any]]:
    """
    Extract embedded raster images from a PDF and save as PNG.

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF file.
    output_dir : str | Path | None
        Directory to save images. Defaults to ``data/processed/``.
    min_width, min_height : int
        Skip tiny decorative images below these pixel dimensions.

    Returns
    -------
    list[dict]
        Each dict contains:
          - path     : Path   (saved PNG path)
          - page     : int
          - index    : int    (image index on that page)
          - width    : int
          - height   : int
          - metadata : dict
    """
    pdf_path = Path(pdf_path)
    if output_dir is None:
        output_dir = pdf_path.parent.parent / "processed"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[dict[str, Any]] = []
    try:
        doc = fitz.open(str(pdf_path))
        for page_num in tqdm(range(len(doc)), desc="Extracting images"):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    if base_image is None:
                        continue

                    img_bytes = base_image["image"]
                    width = base_image["width"]
                    height = base_image["height"]

                    # Skip tiny/decorative images
                    if width < min_width or height < min_height:
                        continue

                    # Save as PNG
                    image = Image.open(io.BytesIO(img_bytes))
                    stem = pdf_path.stem
                    fname = f"{stem}_p{page_num}_img{img_idx}.png"
                    save_path = output_dir / fname
                    image.save(str(save_path), "PNG")

                    extracted.append(
                        {
                            "path": save_path,
                            "page": page_num,
                            "index": img_idx,
                            "width": width,
                            "height": height,
                            "metadata": {
                                "source": pdf_path.name,
                                "page": page_num,
                                "image_index": img_idx,
                            },
                        }
                    )
                except Exception as exc:
                    logger.warning(
                        "Skipped image xref=%d on page %d: %s", xref, page_num, exc
                    )
        doc.close()
        logger.info(
            "Extracted %d images from %s", len(extracted), pdf_path.name
        )
    except Exception as exc:
        logger.error("Failed to extract images from %s: %s", pdf_path, exc)
        raise

    return extracted
