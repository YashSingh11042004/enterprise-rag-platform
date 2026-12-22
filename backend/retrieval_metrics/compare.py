"""Compare two retrieval runs query by query, with a paired bootstrap confidence interval.

Both runs are described as ``{query_id: {metric_name: value}}`` mappings, which
is what ``QueryMetrics.as_dict()`` produces. Only queries present in both runs
are compared. For each metric the per-query deltas (candidate minus baseline)
are resampled with replacement many times. The percentile interval of the
resampled means estimates how much the average difference could move. If the
interval excludes zero the difference is called significant at the chosen
confidence level.

The resampling uses a seeded ``random.Random``, so the same inputs and seed
always produce the same interval. Pass a ``random.Random`` instance instead of
an integer seed to share one generator across several calls.
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Mapping, NamedTuple

logger = logging.getLogger(__name__)

DEFAULT_ITERATIONS = 1000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 0
TIE_EPSILON = 1e-12

RunMetrics = Mapping[str, Mapping[str, float]]


class BootstrapInterval(NamedTuple):
    """Mean of the observed deltas and the percentile interval around it."""

    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class QueryDelta:
    """One query's metric value in both runs and the difference."""

    query_id: str
    baseline: float
    candidate: float

    @property
    def delta(self) -> float:
        """Candidate minus baseline. Positive means the candidate scored higher."""
        return self.candidate - self.baseline


@dataclass(frozen=True)
class MetricComparison:
    """Comparison of one metric across the shared queries."""

    metric: str
    query_count: int
    baseline_mean: float
    candidate_mean: float
    mean_delta: float
    ci_low: float
    ci_high: float
    confidence: float
    wins: int
    losses: int
    ties: int
    deltas: tuple[QueryDelta, ...] = field(default_factory=tuple)

    @property
    def significant(self) -> bool:
        """True when the confidence interval for the mean delta excludes zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    @property
    def verdict(self) -> str:
        """``improved``, ``regressed`` or ``no significant change``."""
        if self.ci_low > 0.0:
            return "improved"
        if self.ci_high < 0.0:
            return "regressed"
        return "no significant change"


@dataclass
class RunComparison:
    """Comparison of two runs: shared queries, unmatched queries and per-metric results."""

    baseline_name: str
    candidate_name: str
    shared_queries: tuple[str, ...]
    only_in_baseline: tuple[str, ...]
    only_in_candidate: tuple[str, ...]
    metrics: dict[str, MetricComparison] = field(default_factory=dict)

    @property
    def metric_names(self) -> list[str]:
        """Compared metric names, in the order they were computed."""
        return list(self.metrics)


def _validate_bootstrap(iterations: int, confidence: float) -> None:
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")


def _rng(seed: int | random.Random | None) -> random.Random:
    if isinstance(seed, random.Random):
        return seed
    return random.Random(seed)


def paired_bootstrap_ci(
    deltas: Iterable[float],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int | random.Random | None = DEFAULT_SEED,
) -> BootstrapInterval:
    """Percentile bootstrap interval for the mean of paired differences.

    A single delta returns a degenerate interval at that value. An empty input
    raises ``ValueError``, because there is nothing to estimate.
    """
    values = [float(v) for v in deltas]
    _validate_bootstrap(iterations, confidence)
    if not values:
        raise ValueError("cannot bootstrap an empty list of deltas")
    observed = sum(values) / len(values)
    if len(values) == 1:
        return BootstrapInterval(observed, observed, observed)
    generator = _rng(seed)
    n = len(values)
    resampled_means: list[float] = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += values[generator.randrange(n)]
        resampled_means.append(total / n)
    resampled_means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = math.floor(alpha * (iterations - 1))
    high_index = math.ceil((1.0 - alpha) * (iterations - 1))
    return BootstrapInterval(observed, resampled_means[low_index], resampled_means[high_index])


def compare_metric(
    metric: str,
    pairs: Iterable[QueryDelta],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int | random.Random | None = DEFAULT_SEED,
) -> MetricComparison:
    """Compare one metric given its paired per-query values.

    Raises ``ValueError`` when ``pairs`` is empty.
    """
    rows = tuple(pairs)
    if not rows:
        raise ValueError(f"no paired queries to compare for metric {metric!r}")
    interval = paired_bootstrap_ci(
        [row.delta for row in rows],
        iterations=iterations,
        confidence=confidence,
        seed=seed,
    )
    wins = sum(1 for row in rows if row.delta > TIE_EPSILON)
    losses = sum(1 for row in rows if row.delta < -TIE_EPSILON)
    return MetricComparison(
        metric=metric,
        query_count=len(rows),
        baseline_mean=sum(row.baseline for row in rows) / len(rows),
        candidate_mean=sum(row.candidate for row in rows) / len(rows),
        mean_delta=interval.mean,
        ci_low=interval.low,
        ci_high=interval.high,
        confidence=confidence,
        wins=wins,
        losses=losses,
        ties=len(rows) - wins - losses,
        deltas=rows,
    )


def compare_runs(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    metrics: Iterable[str] | None = None,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int | random.Random | None = DEFAULT_SEED,
) -> RunComparison:
    """Compare two runs over the queries they share.

    ``metrics`` limits the comparison to the named metrics. By default every
    metric present for all shared queries in both runs is compared. Requesting
    a metric that is missing for some shared query raises ``ValueError``.
    Queries present in only one run are reported separately and not scored.
    """
    shared = sorted(set(baseline) & set(candidate))
    comparison = RunComparison(
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        shared_queries=tuple(shared),
        only_in_baseline=tuple(sorted(set(baseline) - set(candidate))),
        only_in_candidate=tuple(sorted(set(candidate) - set(baseline))),
    )
    if not shared:
        logger.warning("runs %s and %s share no queries", baseline_name, candidate_name)
        return comparison
    names = _resolve_metric_names(shared, baseline, candidate, metrics)
    for name in names:
        pairs = [
            QueryDelta(query_id=query_id,
                       baseline=float(baseline[query_id][name]),
                       candidate=float(candidate[query_id][name]))
            for query_id in shared
        ]
        comparison.metrics[name] = compare_metric(
            name, pairs, iterations=iterations, confidence=confidence, seed=seed
        )
    return comparison


def _resolve_metric_names(
    shared: list[str],
    baseline: RunMetrics,
    candidate: RunMetrics,
    requested: Iterable[str] | None,
) -> list[str]:
    available = set(baseline[shared[0]]) & set(candidate[shared[0]])
    for query_id in shared[1:]:
        available &= set(baseline[query_id]) & set(candidate[query_id])
    if requested is None:
        return sorted(available)
    names = list(dict.fromkeys(requested))
    for name in names:
        if name not in available:
            raise ValueError(f"metric {name!r} is not present for every shared query in both runs")
    return names
