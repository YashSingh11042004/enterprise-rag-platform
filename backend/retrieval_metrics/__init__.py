"""Retrieval quality metrics: graded IR metrics, run comparison with bootstrap, and Markdown reports."""
from retrieval_metrics.compare import (
    BootstrapInterval,
    MetricComparison,
    QueryDelta,
    RunComparison,
    compare_metric,
    compare_runs,
    paired_bootstrap_ci,
)
from retrieval_metrics.ir_metrics import (
    QueryMetrics,
    aggregate,
    average_precision,
    dcg_at_k,
    evaluate_query,
    evaluate_run,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from retrieval_metrics.report import markdown_table, render_comparison, render_run_report

__all__ = [
    "BootstrapInterval",
    "MetricComparison",
    "QueryDelta",
    "QueryMetrics",
    "RunComparison",
    "aggregate",
    "average_precision",
    "compare_metric",
    "compare_runs",
    "dcg_at_k",
    "evaluate_query",
    "evaluate_run",
    "hit_at_k",
    "markdown_table",
    "ndcg_at_k",
    "paired_bootstrap_ci",
    "precision_at_k",
    "recall_at_k",
    "render_comparison",
    "render_run_report",
    "reciprocal_rank",
]
