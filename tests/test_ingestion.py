"""
test_ingestion.py — Unit tests for PDF loading and text chunking.
"""

import pytest

from src.ingestion.chunker import chunk_text


class TestChunker:
    """Tests for the text chunking module."""

    def test_chunk_text_returns_list(self) -> None:
        text = "This is a test. " * 100
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_chunk_text_splits_correctly(self) -> None:
        text = "A" * 1000
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
        for c in chunks:
            assert len(c["text"]) <= 200 + 10  # small tolerance

    def test_chunk_text_preserves_metadata(self) -> None:
        text = "Hello world. " * 50
        meta = {"source": "test.pdf", "page": 0}
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=10, metadata=meta)
        for c in chunks:
            assert c["metadata"]["source"] == "test.pdf"
            assert "chunk_index" in c["metadata"]

    def test_empty_text_returns_empty(self) -> None:
        chunks = chunk_text("", chunk_size=100, chunk_overlap=10)
        assert chunks == []

    def test_short_text_single_chunk(self) -> None:
        text = "Short text."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text."
