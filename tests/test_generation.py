"""
test_generation.py — Unit tests for prompt building.
"""

import pytest

from src.generation.prompt_builder import build_prompt


class TestPromptBuilder:
    """Tests for the prompt construction module."""

    def test_prompt_includes_query(self) -> None:
        prompt = build_prompt(
            query="What is the mortality rate?",
            text_chunks=["Chunk A"],
        )
        assert "What is the mortality rate?" in prompt

    def test_prompt_contains_chunks(self) -> None:
        chunks = ["First chunk text.", "Second chunk text."]
        prompt = build_prompt(query="test", text_chunks=chunks)
        assert "[Chunk 1]" in prompt
        assert "[Chunk 2]" in prompt
        assert "First chunk text." in prompt

    def test_prompt_contains_image_captions(self) -> None:
        prompt = build_prompt(
            query="test",
            text_chunks=["A"],
            image_captions=["X-ray showing fracture"],
        )
        assert "[Image 1]" in prompt
        assert "X-ray showing fracture" in prompt

    def test_prompt_without_images(self) -> None:
        prompt = build_prompt(query="test", text_chunks=["A"])
        assert "IMAGE DESCRIPTIONS" not in prompt

    def test_prompt_has_system_instruction(self) -> None:
        prompt = build_prompt(query="q", text_chunks=["c"])
        assert "medical research assistant" in prompt.lower()

    def test_prompt_has_citation_instruction(self) -> None:
        prompt = build_prompt(query="q", text_chunks=["c"])
        assert "cite" in prompt.lower() or "citation" in prompt.lower()
