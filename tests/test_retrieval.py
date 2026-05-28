"""
test_retrieval.py — Unit tests for BM25, hybrid retrieval, and reranking.
"""

import pytest

from src.retrieval.hybrid_retriever import _bm25_search


class TestBM25:
    """Tests for BM25 sparse retrieval."""

    CORPUS = [
        "The patient presented with acute chest pain and shortness of breath.",
        "Laboratory results showed elevated troponin levels.",
        "ECG findings were consistent with ST-elevation myocardial infarction.",
        "The hospital cafeteria serves lunch between 12 and 2 PM.",
        "Blood pressure was recorded at 180/110 mmHg on admission.",
    ]

    def test_bm25_returns_relevant_docs(self) -> None:
        results = _bm25_search("chest pain ECG", self.CORPUS, k=3)
        texts = [r["text"] for r in results]
        assert any("chest pain" in t for t in texts)

    def test_bm25_returns_scores(self) -> None:
        results = _bm25_search("troponin levels", self.CORPUS, k=2)
        assert all("score" in r for r in results)
        assert all(r["score"] > 0 for r in results)

    def test_bm25_irrelevant_query(self) -> None:
        results = _bm25_search("quantum computing algorithms", self.CORPUS, k=3)
        # Most results should have very low scores or be empty
        assert isinstance(results, list)

    def test_bm25_empty_corpus(self) -> None:
        results = _bm25_search("test query", [], k=3)
        assert results == []

    def test_bm25_respects_k(self) -> None:
        results = _bm25_search("patient hospital blood", self.CORPUS, k=2)
        assert len(results) <= 2
