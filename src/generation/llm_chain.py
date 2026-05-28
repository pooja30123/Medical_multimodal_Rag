"""
llm_chain.py — Call Google Gemini 1.5 Flash for grounded answer generation.

Uses the new google.genai SDK. Accepts retrieved text chunks and image
captions, builds a prompt, and returns the model's response.
"""

from __future__ import annotations

import logging

from google import genai
from google.genai import types

from src import GOOGLE_API_KEY, LLM_MODEL
from src.generation.prompt_builder import build_prompt

logger = logging.getLogger(__name__)

client = genai.Client(
    api_key=GOOGLE_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)


def generate_answer(
    query: str,
    text_chunks: list[str],
    image_captions: list[str] | None = None,
) -> str:
    """
    Generate a grounded clinical answer using Gemini 1.5 Flash.

    Parameters
    ----------
    query : str
        The user's clinical question.
    text_chunks : list[str]
        Retrieved and reranked text chunks.
    image_captions : list[str] | None
        Captions from retrieved images.

    Returns
    -------
    str
        The model's answer with source citations.
    """
    prompt = build_prompt(query, text_chunks, image_captions)
    logger.debug("Prompt length: %d chars", len(prompt))

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=1024,
            ),
        )
        answer = (response.text or "").strip()
        logger.info("Generated answer (%d chars)", len(answer))
        return answer
    except Exception as exc:
        logger.error("Generation failed: %s", exc)
        return f"Error generating answer: {exc}"
