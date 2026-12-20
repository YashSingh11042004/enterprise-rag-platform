"""Hand-computed checks for the evaluation metrics (see #8)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend", "eval"))

from metrics import hit_at_k, hit_rate_at_k, mean_reciprocal_rank, reciprocal_rank  # noqa: E402

# Three queries, each a ranked list of relevance flags, best first.
PER_QUERY = [
    [True, False, False],   # relevant at rank 1
    [False, False, True],   # relevant at rank 3
    [False, False, False],  # never retrieved
]


def test_hit_at_k_counts_only_the_top_k():
    assert hit_at_k(PER_QUERY[1], 3) is True
    assert hit_at_k(PER_QUERY[1], 2) is False
    assert hit_at_k(PER_QUERY[2], 3) is False


def test_hit_rate_at_k():
    assert hit_rate_at_k(PER_QUERY, 1) == pytest.approx(1 / 3)
    assert hit_rate_at_k(PER_QUERY, 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(PER_QUERY[0]) == 1.0
    assert reciprocal_rank(PER_QUERY[1]) == pytest.approx(1 / 3)
    assert reciprocal_rank(PER_QUERY[2]) == 0.0


def test_mean_reciprocal_rank_hand_computed():
    # (1 + 1/3 + 0) / 3 = 4/9
    assert mean_reciprocal_rank(PER_QUERY) == pytest.approx(4 / 9)


def test_empty_input_gives_zero():
    assert hit_rate_at_k([], 5) == 0.0
    assert mean_reciprocal_rank([]) == 0.0
