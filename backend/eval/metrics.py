"""Retrieval metrics for the evaluation harness. Pure Python, no ML dependencies.

Each query is represented by a list of booleans, best-ranked result first.
True means that result is relevant to the query.
"""
from typing import Sequence


def hit_at_k(relevance: Sequence[bool], k: int) -> bool:
    """True if any of the top k ranked results is relevant."""
    return any(relevance[:k])


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    """1 / rank of the first relevant result, or 0.0 if none is relevant."""
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(per_query: Sequence[Sequence[bool]], k: int) -> float:
    """Fraction of queries with a relevant result in the top k."""
    if not per_query:
        return 0.0
    return sum(hit_at_k(r, k) for r in per_query) / len(per_query)


def mean_reciprocal_rank(per_query: Sequence[Sequence[bool]]) -> float:
    """Mean of the reciprocal rank of the first relevant result per query."""
    if not per_query:
        return 0.0
    return sum(reciprocal_rank(r) for r in per_query) / len(per_query)
