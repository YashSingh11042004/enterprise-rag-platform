"""Reciprocal rank fusion (RRF) of several ranked result lists.

Each item scores ``weight / (k + rank)`` in every list that contains it, where ``rank`` is
1-based. The scores are summed across lists. Rank-based fusion needs no score calibration,
so lists from BM25, a vector index and a keyword filter can be combined directly.

Ties are broken deterministically, in this order:

1. higher fused score,
2. more supporting lists,
3. better (smaller) best rank in any list,
4. the lexicographic order of ``str(key)``.

The output therefore never depends on the order of the input lists or on hash seeds.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_K = 60
_SCORE_DECIMALS = 12


@dataclass(frozen=True)
class FusedResult:
    """One fused item.

    ``ranks`` maps the index of each input list that contained the item to its 1-based rank
    in that list. ``item`` is the first occurrence of the item in input order.
    """

    key: Hashable
    item: Any
    score: float
    ranks: Mapping[int, int]

    @property
    def support(self) -> int:
        """Number of input lists that contained this item."""
        return len(self.ranks)

    @property
    def best_rank(self) -> int:
        """Smallest rank the item achieved in any list."""
        return min(self.ranks.values())


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Any]],
    *,
    k: int = DEFAULT_K,
    weights: Sequence[float] | None = None,
    key: Callable[[Any], Hashable] | None = None,
    top_n: int | None = None,
) -> list[FusedResult]:
    """Fuse ``ranked_lists`` (each best first) into a single ranking.

    ``k`` damps the advantage of top ranks; the conventional value is 60. ``weights`` scales
    each list's contribution and must have one non-negative entry per list. ``key`` maps an
    item to its identity; the default uses the item itself, so items must be hashable unless
    a key function is given. Within one list, a repeated item counts only at its first
    position.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if top_n is not None and top_n < 0:
        raise ValueError("top_n must not be negative")
    if weights is None:
        list_weights = [1.0] * len(ranked_lists)
    else:
        list_weights = [float(w) for w in weights]
        if len(list_weights) != len(ranked_lists):
            raise ValueError("weights must have one entry per ranked list")
        if any(w < 0 for w in list_weights):
            raise ValueError("weights must be non-negative")

    key_of: Callable[[Any], Hashable] = key if key is not None else (lambda item: item)
    scores: dict[Hashable, float] = {}
    items: dict[Hashable, Any] = {}
    ranks: dict[Hashable, dict[int, int]] = {}

    for list_index, (ranked, weight) in enumerate(zip(ranked_lists, list_weights)):
        seen_in_list: set[Hashable] = set()
        rank = 0
        for item in ranked:
            item_key = key_of(item)
            if item_key in seen_in_list:
                continue
            seen_in_list.add(item_key)
            rank += 1
            scores[item_key] = scores.get(item_key, 0.0) + weight / (k + rank)
            items.setdefault(item_key, item)
            ranks.setdefault(item_key, {})[list_index] = rank

    results = [
        FusedResult(
            key=item_key,
            item=items[item_key],
            score=round(scores[item_key], _SCORE_DECIMALS),
            ranks=dict(ranks[item_key]),
        )
        for item_key in scores
    ]
    results.sort(
        key=lambda result: (
            -result.score,
            -result.support,
            result.best_rank,
            str(result.key),
        )
    )
    logger.debug("fused %d lists into %d items", len(ranked_lists), len(results))
    if top_n is not None:
        return results[:top_n]
    return results
