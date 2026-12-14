"""Unit tests for keyword reranker (pure Python, no ML dependencies)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from reranker.reranker import rerank_by_keyword


def test_keyword_reranker_ignores_substring_matches():
    chunks = [
        {"id": "1", "text": "Distributed object storage architecture", "score": 0.5},
        {"id": "2", "text": "Unrelated document text", "score": 0.5},
    ]
    ranked = rerank_by_keyword("rag", chunks)
    assert all(c["keyword_matches"] == 0 for c in ranked)
    assert all(c["score"] == 0.5 for c in ranked)


def test_keyword_reranker_matches_hyphenated_whole_word():
    chunks = [
        {"id": "storage", "text": "Distributed object storage architecture", "score": 0.6},
        {"id": "rag", "text": "RAG-based retrieval pipeline", "score": 0.5},
    ]
    ranked = rerank_by_keyword("rag", chunks)
    assert ranked[0]["id"] == "rag"
    assert ranked[0]["keyword_matches"] == 1
    assert ranked[0]["score"] == 0.65
    assert ranked[1]["id"] == "storage"
    assert ranked[1]["keyword_matches"] == 0
    assert ranked[1]["score"] == 0.6


def test_keyword_reranker_preserves_whole_word_ranking():
    chunks = [
        {"id": "none", "text": "Completely unrelated content", "score": 0.55},
        {"id": "one", "text": "Vector database indexing", "score": 0.5},
        {"id": "both", "text": "Vector database and hybrid search", "score": 0.5},
    ]
    ranked = rerank_by_keyword("vector hybrid", chunks)
    assert [c["id"] for c in ranked] == ["both", "one", "none"]
    assert ranked[0]["keyword_matches"] == 2
    assert ranked[1]["keyword_matches"] == 1
    assert ranked[2]["keyword_matches"] == 0
