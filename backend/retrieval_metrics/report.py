"""Markdown rendering for retrieval run metrics and run comparisons.

Output is plain GitHub-flavoured Markdown: tables with a header row, pipes in
cell text escaped, and missing values shown as ``-``. Metric names such as
``ndcg@5`` are displayed as ``nDCG@5``, and metrics are listed in a fixed family
order (precision, recall, hit, nDCG, reciprocal rank, average precision) so
reports line up across runs.
"""
from __future__ import annotations

import math
import re
from typing import Mapping, Sequence

from retrieval_metrics.compare import MetricComparison, RunComparison

_METRIC_RE = re.compile(r"^(?P<family>[a-z_]+)(?:@(?P<k>\d+))?$")
_FAMILY_ORDER: dict[str, int] = {
    "precision": 0,
    "recall": 1,
    "hit": 2,
    "ndcg": 3,
    "reciprocal_rank": 4,
    "average_precision": 5,
}
_FAMILY_LABELS: dict[str, str] = {
    "precision": "P",
    "recall": "R",
    "hit": "Hit",
    "ndcg": "nDCG",
    "reciprocal_rank": "RR / MRR",
    "average_precision": "AP / MAP",
}


def display_name(metric: str) -> str:
    """Human label for a metric name, e.g. ``precision@3`` -> ``P@3``."""
    match = _METRIC_RE.match(metric)
    if match is None:
        return metric
    family = match["family"]
    label = _FAMILY_LABELS.get(family, metric)
    if match["k"] is None:
        return label
    return f"{label}@{match['k']}"


def metric_sort_key(metric: str) -> tuple[int, int, str]:
    """Sort key placing known families in ``_FAMILY_ORDER`` and cutoffs numerically."""
    match = _METRIC_RE.match(metric)
    if match is None:
        return (len(_FAMILY_ORDER), 0, metric)
    family = match["family"]
    k = int(match["k"]) if match["k"] is not None else 0
    return (_FAMILY_ORDER.get(family, len(_FAMILY_ORDER)), k, metric)


def format_value(value: object, digits: int = 4) -> str:
    """Format a cell value: floats to ``digits`` places, NaN and None as ``-``."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def _escape(cell: str) -> str:
    return cell.replace("|", "\\|").replace("\n", " ")


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]], digits: int = 4) -> str:
    """Render a Markdown table. Every row must have exactly one cell per header."""
    if not headers:
        raise ValueError("a table needs at least one column")
    width = len(headers)
    lines = [
        "| " + " | ".join(_escape(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for index, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"row {index} has {len(row)} cells, expected {width}")
        lines.append("| " + " | ".join(_escape(format_value(c, digits)) for c in row) + " |")
    return "\n".join(lines)


def render_run_report(
    name: str,
    aggregate: Mapping[str, float],
    per_query: Mapping[str, Mapping[str, float]] | None = None,
    digits: int = 4,
) -> str:
    """Render one run: an aggregate metrics table and, optionally, a per-query table.

    An empty ``aggregate`` is reported as having no evaluated queries.
    """
    lines = [f"## Run: {_escape(name)}", ""]
    if not aggregate:
        lines.append("_No queries were evaluated._")
        return "\n".join(lines) + "\n"
    metrics = sorted(aggregate, key=metric_sort_key)
    lines.append(markdown_table(
        ["Metric", "Mean"],
        [[display_name(m), aggregate[m]] for m in metrics],
        digits,
    ))
    if per_query:
        lines.extend(["", "### Per query", ""])
        query_ids = sorted(per_query)
        metric_columns = sorted(
            {m for row in per_query.values() for m in row},
            key=metric_sort_key,
        )
        lines.append(markdown_table(
            ["Query", *(display_name(m) for m in metric_columns)],
            [
                [query_id, *(per_query[query_id].get(m) for m in metric_columns)]
                for query_id in query_ids
            ],
            digits,
        ))
    return "\n".join(lines) + "\n"


def _summary_row(comparison: MetricComparison, digits: int) -> list[object]:
    interval = f"[{format_value(comparison.ci_low, digits)}, {format_value(comparison.ci_high, digits)}]"
    return [
        display_name(comparison.metric),
        comparison.query_count,
        comparison.baseline_mean,
        comparison.candidate_mean,
        comparison.mean_delta,
        interval,
        f"{comparison.wins} / {comparison.losses} / {comparison.ties}",
        comparison.verdict,
    ]


def render_comparison(
    comparison: RunComparison,
    *,
    digits: int = 3,
    worst_n: int = 3,
) -> str:
    """Render a run comparison: a summary table, then the worst per-query regressions.

    ``worst_n`` limits how many regressions are listed per metric. Metrics with
    no losing query get no regression table.
    """
    if worst_n < 1:
        raise ValueError(f"worst_n must be at least 1, got {worst_n}")
    title = f"## Comparison: {_escape(comparison.baseline_name)} vs {_escape(comparison.candidate_name)}"
    lines = [title, ""]
    lines.append(
        f"Shared queries: {len(comparison.shared_queries)}. "
        f"Only in {_escape(comparison.baseline_name)}: {len(comparison.only_in_baseline)}. "
        f"Only in {_escape(comparison.candidate_name)}: {len(comparison.only_in_candidate)}."
    )
    if not comparison.metrics:
        lines.extend(["", "_No shared queries to compare._"])
        return "\n".join(lines) + "\n"
    ordered = sorted(comparison.metrics, key=metric_sort_key)
    confidence = comparison.metrics[ordered[0]].confidence
    lines.extend(["", markdown_table(
        ["Metric", "Queries", "Baseline", "Candidate", "Mean delta",
         f"{confidence:.0%} CI", "Wins / losses / ties", "Verdict"],
        [_summary_row(comparison.metrics[m], digits) for m in ordered],
        digits,
    )])
    for name in ordered:
        metric = comparison.metrics[name]
        losing = sorted((d for d in metric.deltas if d.delta < 0), key=lambda d: (d.delta, d.query_id))
        if not losing:
            continue
        lines.extend(["", f"### Largest regressions: {display_name(name)}", ""])
        lines.append(markdown_table(
            ["Query", "Baseline", "Candidate", "Delta"],
            [[d.query_id, d.baseline, d.candidate, d.delta] for d in losing[:worst_n]],
            digits,
        ))
    return "\n".join(lines) + "\n"
