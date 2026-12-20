"""Unit tests for keyword reranking (pure Python, no ML dependencies)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from reranker.reranker import rerank_by_keyword


def test_query_word_does_not_match_inside_longer_word():
    # 'rag' is a substring of 'storage' but not a whole word there.
    chunks = [{"text": "Our storage layer keeps data durable.", "score": 0.5}]
    result = rerank_by_keyword("rag pipeline", chunks)
    assert result[0]["keyword_matches"] == 0
    assert result[0]["score"] == 0.5


def test_query_word_matches_whole_word_with_punctuation():
    # 'RAG-based' splits into the whole word 'rag' and 'based'.
    chunks = [{"text": "This is a RAG-based system.", "score": 0.5}]
    result = rerank_by_keyword("rag pipeline", chunks)
    assert result[0]["keyword_matches"] == 1


def test_clear_whole_word_matches_are_unchanged():
    chunks = [
        {"text": "The retrieval pipeline uses embeddings.", "score": 0.5},
        {"text": "Nothing relevant here at all.", "score": 0.5},
    ]
    result = rerank_by_keyword("retrieval pipeline", chunks, keyword_boost=0.15)
    assert result[0]["text"].startswith("The retrieval pipeline")
    assert result[0]["keyword_matches"] == 2
    assert result[0]["score"] == round(0.5 + 1.0 * 0.15, 4)
    assert result[1]["keyword_matches"] == 0
    assert result[1]["score"] == 0.5


def test_match_is_case_insensitive():
    chunks = [{"text": "RETRIEVAL Pipeline", "score": 0.5}]
    result = rerank_by_keyword("retrieval pipeline", chunks)
    assert result[0]["keyword_matches"] == 2

