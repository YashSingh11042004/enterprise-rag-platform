"""Hybrid retrieval tests (see #7). The integration tests need CHUNK_ENGINE_BIN."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from rag.hybrid import bm25_scores, fuse_scores, hybrid_rank  # noqa: E402

BINARY = os.environ.get("CHUNK_ENGINE_BIN", "")
needs_binary = pytest.mark.skipif(not BINARY, reason="set CHUNK_ENGINE_BIN to run the Rust integration tests")

# Vector similarities 0.60, 0.55, 0.40. The keyword match is the middle chunk.
ITEMS = [
    {"text": "general notes about cooling", "score": 0.60, "source": "a", "page": 1},
    {"text": "Quorvax maintenance schedule", "score": 0.55, "source": "b", "page": 1},
    {"text": "office kitchen rota", "score": 0.40, "source": "c", "page": 1},
]


def test_fuse_prefers_exact_keyword_match_over_stronger_vector_match():
    vector = [item["score"] for item in ITEMS]
    keyword = [0.0, 3.2, 0.0]
    assert max(range(3), key=lambda i: vector[i]) == 0  # vector-only top result
    fused = fuse_scores(vector, keyword, bm25_weight=0.4)
    assert max(range(3), key=lambda i: fused[i]) == 1


def test_fuse_with_zero_bm25_weight_keeps_vector_order():
    vector = [0.60, 0.55, 0.40]
    fused = fuse_scores(vector, [0.0, 3.2, 0.0], bm25_weight=0.0)
    assert sorted(range(3), key=lambda i: -fused[i]) == [0, 1, 2]


def test_fuse_with_no_keyword_matches_falls_back_to_vector_order():
    fused = fuse_scores([0.60, 0.55, 0.40], [0.0, 0.0, 0.0], bm25_weight=0.4)
    assert sorted(range(3), key=lambda i: -fused[i]) == [0, 1, 2]


def test_fuse_rejects_weight_outside_zero_to_one():
    with pytest.raises(ValueError):
        fuse_scores([0.5], [1.0], bm25_weight=1.5)


@needs_binary
def test_bm25_scores_align_with_input_order():
    texts = ["general notes about cooling", "Quorvax maintenance schedule", "office kitchen rota"]
    scores = bm25_scores("Quorvax", texts, Path(BINARY))
    assert len(scores) == 3
    assert scores[1] > 0
    assert scores[0] == 0 and scores[2] == 0


@needs_binary
def test_hybrid_ranks_exact_identifier_above_vector_only():
    vector_only_top = max(ITEMS, key=lambda item: item["score"])
    hybrid = hybrid_rank("Quorvax", ITEMS, top_k=3, binary=BINARY)
    assert vector_only_top["source"] == "a"
    assert hybrid[0]["source"] == "b"
    assert hybrid[0]["bm25_score"] > 0


def test_missing_binary_raises_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="binary not found"):
        hybrid_rank("Quorvax", ITEMS, top_k=1, binary=str(tmp_path / "missing"))
