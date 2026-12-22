"""Information retrieval metrics over ranked document ids, with graded relevance.

Inputs
    ``ranked``   the retrieved document ids for one query, best first;
    ``relevant`` either a collection of relevant ids (binary relevance) or a
                 mapping ``{doc_id: grade}`` (graded relevance). A grade above
                 zero counts as relevant for the binary metrics.

Conventions
    * A ranking that lists the same id twice keeps only the first occurrence.
    * precision@k divides by ``k`` even when fewer than ``k`` results were
      retrieved, so an empty ranking scores 0.0 rather than failing.
    * Every metric returns 0.0 when the relevance set is empty. No metric
      divides by zero.
    * nDCG uses gain ``2**grade - 1`` (``gain="exp"``, the common web-search
      convention) or the raw grade (``gain="linear"``).

Hit@k and reciprocal rank reuse ``backend/eval/metrics.py`` so the evaluation
harness and this package cannot drift apart.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from eval.metrics import hit_at_k as _binary_hit_at_k
from eval.metrics import reciprocal_rank as _binary_reciprocal_rank

logger = logging.getLogger(__name__)

DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)
GAIN_MODES: tuple[str, ...] = ("exp", "linear")

Relevance = Collection[str] | Mapping[str, float]


def clean_ranking(ranked: Sequence[str]) -> list[str]:
    """Drop repeated ids from a ranking, keeping the first (best) occurrence."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for doc_id in ranked:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        cleaned.append(doc_id)
    if len(cleaned) != len(ranked):
        logger.debug("ranking had %d duplicate ids", len(ranked) - len(cleaned))
    return cleaned


def relevant_ids(relevant: Relevance) -> frozenset[str]:
    """Ids that count as relevant: every id in a collection, or every id with grade > 0."""
    if isinstance(relevant, Mapping):
        return frozenset(doc_id for doc_id, grade in relevant.items() if grade > 0)
    return frozenset(relevant)


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def _relevance_flags(ranked: Sequence[str], relevant: Relevance) -> list[bool]:
    rel = relevant_ids(relevant)
    return [doc_id in rel for doc_id in clean_ranking(ranked)]


def precision_at_k(ranked: Sequence[str], relevant: Relevance, k: int) -> float:
    """Share of the top ``k`` results that are relevant (denominator is always ``k``)."""
    _check_k(k)
    top = clean_ranking(ranked)[:k]
    if not top:
        return 0.0
    rel = relevant_ids(relevant)
    return sum(1 for doc_id in top if doc_id in rel) / k


def recall_at_k(ranked: Sequence[str], relevant: Relevance, k: int) -> float:
    """Share of the relevant documents found in the top ``k``. 0.0 if there are none."""
    _check_k(k)
    rel = relevant_ids(relevant)
    if not rel:
        return 0.0
    top = clean_ranking(ranked)[:k]
    return sum(1 for doc_id in top if doc_id in rel) / len(rel)


def hit_at_k(ranked: Sequence[str], relevant: Relevance, k: int) -> float:
    """1.0 if any of the top ``k`` results is relevant, otherwise 0.0."""
    _check_k(k)
    return 1.0 if _binary_hit_at_k(_relevance_flags(ranked, relevant), k) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Relevance) -> float:
    """1 / rank of the first relevant result, or 0.0 if none is relevant."""
    return _binary_reciprocal_rank(_relevance_flags(ranked, relevant))


def average_precision(ranked: Sequence[str], relevant: Relevance) -> float:
    """Mean of precision@i over the ranks i that hold a relevant document.

    The sum is divided by the total number of relevant documents, so relevant
    documents that were never retrieved pull the score down. 0.0 if the
    relevance set is empty.
    """
    rel = relevant_ids(relevant)
    if not rel:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(clean_ranking(ranked), start=1):
        if doc_id in rel:
            hits += 1
            total += hits / rank
    return total / len(rel)


def dcg_at_k(gains: Sequence[float], k: int, gain: str = "exp") -> float:
    """Discounted cumulative gain of the first ``k`` gains, in ranking order.

    Each gain is mapped to ``2**g - 1`` for ``gain="exp"`` or ``g`` for
    ``gain="linear"``, then discounted by ``log2(rank + 1)``. Negative grades
    raise ``ValueError``.
    """
    _check_k(k)
    if gain not in GAIN_MODES:
        raise ValueError(f"gain must be one of {GAIN_MODES}, got {gain!r}")
    total = 0.0
    for position, grade in enumerate(gains[:k], start=1):
        if grade < 0:
            raise ValueError(f"relevance grades must not be negative, got {grade}")
        value = (2.0 ** grade - 1.0) if gain == "exp" else float(grade)
        total += value / math.log2(position + 1)
    return total


def ndcg_at_k(
    ranked: Sequence[str],
    grades: Mapping[str, float],
    k: int,
    gain: str = "exp",
) -> float:
    """Normalised DCG: DCG of the ranking divided by the DCG of the ideal ordering.

    The ideal ordering sorts every positively graded document by grade. Returns
    0.0 when no document has a positive grade. Negative grades raise
    ``ValueError``.
    """
    _check_k(k)
    if any(grade < 0 for grade in grades.values()):
        raise ValueError("relevance grades must not be negative")
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k, gain)
    if ideal_dcg == 0.0:
        return 0.0
    actual = [float(grades.get(doc_id, 0.0)) for doc_id in clean_ranking(ranked)]
    return dcg_at_k(actual, k, gain) / ideal_dcg


@dataclass(frozen=True)
class QueryMetrics:
    """All metrics for one query, keyed by cutoff ``k`` where applicable."""

    query_id: str
    precision: Mapping[int, float] = field(default_factory=dict)
    recall: Mapping[int, float] = field(default_factory=dict)
    hit: Mapping[int, float] = field(default_factory=dict)
    ndcg: Mapping[int, float] = field(default_factory=dict)
    reciprocal_rank: float = 0.0
    average_precision: float = 0.0
    relevant_count: int = 0

    def as_dict(self) -> dict[str, float]:
        """Flat ``{metric_name: value}`` mapping, e.g. ``ndcg@5`` or ``reciprocal_rank``."""
        flat: dict[str, float] = {}
        for k in sorted(self.precision):
            flat[f"precision@{k}"] = self.precision[k]
            flat[f"recall@{k}"] = self.recall[k]
            flat[f"hit@{k}"] = self.hit[k]
            flat[f"ndcg@{k}"] = self.ndcg[k]
        flat["reciprocal_rank"] = self.reciprocal_rank
        flat["average_precision"] = self.average_precision
        return flat


def evaluate_query(
    query_id: str,
    ranked: Sequence[str],
    grades: Mapping[str, float],
    ks: Iterable[int] = DEFAULT_KS,
    gain: str = "exp",
) -> QueryMetrics:
    """Compute every metric for one query.

    ``grades`` maps judged document ids to graded relevance. Documents with a
    grade of zero are judged non-relevant, and documents that are not in
    ``grades`` count as non-relevant too.
    """
    cutoffs = normalise_ks(ks)
    relevant = relevant_ids(grades)
    return QueryMetrics(
        query_id=query_id,
        precision={k: precision_at_k(ranked, relevant, k) for k in cutoffs},
        recall={k: recall_at_k(ranked, relevant, k) for k in cutoffs},
        hit={k: hit_at_k(ranked, relevant, k) for k in cutoffs},
        ndcg={k: ndcg_at_k(ranked, grades, k, gain=gain) for k in cutoffs},
        reciprocal_rank=reciprocal_rank(ranked, relevant),
        average_precision=average_precision(ranked, relevant),
        relevant_count=len(relevant),
    )


def normalise_ks(ks: Iterable[int]) -> tuple[int, ...]:
    """Sorted, de-duplicated cutoffs. Raises ``ValueError`` for an empty or invalid list."""
    cutoffs = sorted(set(ks))
    if not cutoffs:
        raise ValueError("at least one cutoff k is required")
    for k in cutoffs:
        _check_k(k)
    return tuple(cutoffs)


def evaluate_run(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    ks: Iterable[int] = DEFAULT_KS,
    gain: str = "exp",
) -> dict[str, QueryMetrics]:
    """Evaluate a run against judgments, one ``QueryMetrics`` per judged query.

    Only queries that appear in ``qrels`` are scored. A judged query with no
    entry in ``run`` is scored as if nothing was retrieved. Queries present in
    the run but never judged are ignored.
    """
    cutoffs = normalise_ks(ks)
    return {
        query_id: evaluate_query(query_id, run.get(query_id, []), qrels[query_id], cutoffs, gain)
        for query_id in sorted(qrels)
    }


def aggregate(per_query: Mapping[str, QueryMetrics] | Iterable[QueryMetrics]) -> dict[str, float]:
    """Mean of every metric over the queries. Returns ``{}`` when there are no queries.

    Averaged ``hit@k`` is the hit rate, averaged ``reciprocal_rank`` is MRR and
    averaged ``average_precision`` is MAP.
    """
    items = per_query.values() if isinstance(per_query, Mapping) else per_query
    dicts = [metrics.as_dict() for metrics in items]
    return mean_of_dicts(dicts)


def mean_of_dicts(rows: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Average each key over the rows that contain it. Returns ``{}`` for no rows."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in rows:
        for name, value in row.items():
            totals[name] = totals.get(name, 0.0) + float(value)
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in sorted(totals)}
