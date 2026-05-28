"""
prompt_builder.py — Construct grounded clinical prompts for Gemini.

Assembles retrieved text chunks and image captions into a structured
prompt that instructs the LLM to answer with source citations.
"""

from __future__ import annotations


SYSTEM_INSTRUCTION = """\
You are a medical research assistant. Answer the user's question using ONLY
the context provided below. Follow these rules strictly:

1. Base your answer entirely on the provided text chunks and image descriptions.
2. Cite your sources using [Chunk N] or [Image N] notation.
3. If the context does not contain enough information, say:
   "The provided documents do not contain sufficient information to answer this question."
4. Be precise, use clinical terminology where appropriate, and structure
   your answer clearly.
5. Do NOT fabricate information beyond what is in the context.
"""


def build_prompt(
    query: str,
    text_chunks: list[str],
    image_captions: list[str] | None = None,
) -> str:
    """
    Build a grounded prompt with retrieved context.

    Parameters
    ----------
    query : str
        The user's clinical question.
    text_chunks : list[str]
        Retrieved and reranked text chunks.
    image_captions : list[str] | None
        Captions from retrieved medical images.

    Returns
    -------
    str
        The full prompt string ready for Gemini.
    """
    parts: list[str] = [SYSTEM_INSTRUCTION, ""]

    # ── Text context ───────────────────────────────────────
    parts.append("=== RETRIEVED TEXT CHUNKS ===")
    for idx, chunk in enumerate(text_chunks, 1):
        parts.append(f"[Chunk {idx}]:\n{chunk}\n")

    # ── Image context ──────────────────────────────────────
    if image_captions:
        parts.append("=== RETRIEVED IMAGE DESCRIPTIONS ===")
        for idx, caption in enumerate(image_captions, 1):
            parts.append(f"[Image {idx}]:\n{caption}\n")

    # ── User query ─────────────────────────────────────────
    parts.append("=== USER QUESTION ===")
    parts.append(query)
    parts.append("")
    parts.append("Answer (with citations):")

    return "\n".join(parts)
