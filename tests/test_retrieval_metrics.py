"""Tests for backend/retrieval_metrics: IR metrics, run comparison with bootstrap, and Markdown reports."""
import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from retrieval_metrics.compare import (  # noqa: E402
    QueryDelta,
    compare_metric,
    compare_runs,
    paired_bootstrap_ci,
)
from retrieval_metrics.ir_metrics import (  # noqa: E402
    aggregate,
    average_precision,
    clean_ranking,
    dcg_at_k,
    evaluate_query,
    evaluate_run,
    hit_at_k,
    mean_of_dicts,
    ndcg_at_k,
    normalise_ks,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from retrieval_metrics.report import (  # noqa: E402
    display_name,
    format_value,
    markdown_table,
    metric_sort_key,
    render_comparison,
    render_run_report,
)

RANKING = ["a", "b", "c", "d", "e"]


# ---------------------------------------------------------------- binary IR metrics


def test_clean_ranking_keeps_first_occurrence():
    assert clean_ranking(["x", "y", "x", "z", "y"]) == ["x", "y", "z"]


def test_precision_at_k_divides_by_k_even_with_short_rankings():
    relevant = {"a", "c"}
    assert precision_at_k(RANKING, relevant, 1) == 1.0
    assert precision_at_k(RANKING, relevant, 3) == pytest.approx(2 / 3)
    assert precision_at_k(["a"], relevant, 5) == pytest.approx(1 / 5)
    assert precision_at_k([], relevant, 3) == 0.0


def test_precision_ignores_repeated_ids_in_the_ranking():
    assert precision_at_k(["a", "a", "a", "b"], {"a"}, 2) == pytest.approx(0.5)


def test_recall_at_k_and_empty_relevance_set():
    relevant = {"a", "c", "z"}  # "z" is never retrieved
    assert recall_at_k(RANKING, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(RANKING, relevant, 10) == pytest.approx(2 / 3)
    assert recall_at_k(RANKING, set(), 5) == 0.0
    assert precision_at_k(RANKING, set(), 5) == 0.0
    assert hit_at_k(RANKING, set(), 5) == 0.0


def test_hit_at_k_and_reciprocal_rank_per_query():
    assert hit_at_k(RANKING, {"c"}, 3) == 1.0
    assert hit_at_k(RANKING, {"c"}, 2) == 0.0
    assert reciprocal_rank(RANKING, {"c", "e"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKING, {"zz"}) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_average_precision_hand_computed():
    # Relevant at ranks 1, 3, 5 with a fourth relevant document never retrieved:
    # AP = (1/1 + 2/3 + 3/5) / 4
    relevant = {"a", "c", "e", "missing"}
    expected = (1 / 1 + 2 / 3 + 3 / 5) / 4
    assert average_precision(RANKING, relevant) == pytest.approx(expected)


def test_average_precision_with_empty_relevance_is_zero():
    assert average_precision(RANKING, []) == 0.0
    assert average_precision([], {"a"}) == 0.0


def test_invalid_cutoffs_raise():
    with pytest.raises(ValueError):
        precision_at_k(RANKING, {"a"}, 0)
    with pytest.raises(ValueError):
        recall_at_k(RANKING, {"a"}, -1)
    with pytest.raises(ValueError):
        normalise_ks([])
    with pytest.raises(ValueError):
        normalise_ks([3, 0])


# ---------------------------------------------------------------- graded nDCG


def test_dcg_exponential_gain_matches_formula():
    gains = [3, 2, 0, 1]
    expected = 7 / math.log2(2) + 3 / math.log2(3) + 0 + 1 / math.log2(5)
    assert dcg_at_k(gains, 4) == pytest.approx(expected)


def test_dcg_linear_gain_and_cutoff():
    assert dcg_at_k([3, 2, 1], 2, gain="linear") == pytest.approx(3 + 2 / math.log2(3))
    with pytest.raises(ValueError):
        dcg_at_k([1], 1, gain="quadratic")
    with pytest.raises(ValueError):
        dcg_at_k([1, -1], 2)


def test_ndcg_known_value_with_graded_relevance():
    grades = {"d1": 3, "d2": 2, "d3": 0, "d4": 1}
    ranking = ["d3", "d1", "d2", "d4"]
    actual = 0 / math.log2(2) + 7 / math.log2(3) + 3 / math.log2(4) + 1 / math.log2(5)
    ideal = 7 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranking, grades, 4) == pytest.approx(actual / ideal)
    assert ndcg_at_k(ranking, grades, 4) == pytest.approx(0.67575, abs=1e-4)


def test_ndcg_is_one_for_ideal_ordering_and_respects_cutoff():
    grades = {"best": 3, "good": 2, "fair": 1}
    assert ndcg_at_k(["best", "good", "fair"], grades, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["best", "good", "fair", "junk"], grades, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["fair", "best"], grades, 2) < 1.0


def test_ndcg_with_no_relevant_documents_is_zero_not_an_error():
    assert ndcg_at_k(RANKING, {}, 5) == 0.0
    assert ndcg_at_k(RANKING, {"a": 0.0, "b": 0.0}, 5) == 0.0


def test_ndcg_rejects_negative_grades():
    with pytest.raises(ValueError):
        ndcg_at_k(RANKING, {"a": -1}, 3)


def test_ndcg_cutoff_beyond_ranking_length_is_fine():
    grades = {"a": 1, "b": 1}
    assert ndcg_at_k(["a"], grades, 10) == pytest.approx(1 / (1 / math.log2(2) + 1 / math.log2(3)))


# ---------------------------------------------------------------- per query and per run


def test_evaluate_query_produces_all_metrics_and_flat_keys():
    grades = {"a": 2, "c": 1}
    metrics = evaluate_query("q1", RANKING, grades, ks=[1, 3])
    assert metrics.relevant_count == 2
    assert metrics.precision[1] == 1.0
    assert metrics.recall[3] == 1.0
    flat = metrics.as_dict()
    assert set(flat) == {
        "precision@1", "recall@1", "hit@1", "ndcg@1",
        "precision@3", "recall@3", "hit@3", "ndcg@3",
        "reciprocal_rank", "average_precision",
    }
    assert flat["reciprocal_rank"] == 1.0


def test_evaluate_query_with_empty_judgments_is_all_zero():
    metrics = evaluate_query("empty", RANKING, {}, ks=[5])
    assert metrics.relevant_count == 0
    assert all(value == 0.0 for value in metrics.as_dict().values())


def test_grade_zero_is_not_relevant():
    metrics = evaluate_query("q", ["a", "b"], {"a": 0, "b": 1}, ks=[1, 2])
    assert metrics.precision[1] == 0.0
    assert metrics.precision[2] == pytest.approx(0.5)
    assert metrics.relevant_count == 1


def test_evaluate_run_scores_only_judged_queries_and_treats_missing_runs_as_empty():
    run = {"q1": ["a", "b"], "q3": ["x"]}  # "q3" is not judged, "q2" is judged but missing
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    results = evaluate_run(run, qrels, ks=[1])
    assert list(results) == ["q1", "q2"]
    assert results["q1"].precision[1] == 1.0
    assert results["q2"].precision[1] == 0.0


def test_aggregate_is_mean_of_per_query_values_and_empty_is_empty():
    run = {"q1": ["a"], "q2": ["z", "a"]}
    qrels = {"q1": {"a": 1}, "q2": {"a": 1}}
    summary = aggregate(evaluate_run(run, qrels, ks=[1]))
    assert summary["hit@1"] == pytest.approx(0.5)
    assert summary["reciprocal_rank"] == pytest.approx((1.0 + 0.5) / 2)
    assert summary["precision@1"] == pytest.approx(0.5)
    assert aggregate({}) == {}
    assert aggregate([]) == {}


def test_mean_of_dicts_handles_missing_keys_per_row():
    merged = mean_of_dicts([{"a": 1.0, "b": 2.0}, {"a": 3.0}])
    assert merged == {"a": pytest.approx(2.0), "b": pytest.approx(2.0)}
    assert mean_of_dicts([]) == {}


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_is_reproducible_with_fixed_seed():
    deltas = [0.1, -0.05, 0.2, 0.0, 0.15, -0.1, 0.05, 0.3]
    first = paired_bootstrap_ci(deltas, seed=42)
    second = paired_bootstrap_ci(deltas, seed=42)
    assert first == second


def test_bootstrap_accepts_a_shared_random_generator():
    deltas = [0.1, 0.2, -0.3, 0.4]
    assert paired_bootstrap_ci(deltas, seed=random.Random(5)) == paired_bootstrap_ci(deltas, seed=random.Random(5))


def test_bootstrap_different_seeds_can_change_interval_but_not_mean():
    deltas = [0.1, -0.05, 0.2, 0.0, 0.15, -0.1, 0.05, 0.3]
    a = paired_bootstrap_ci(deltas, seed=1)
    b = paired_bootstrap_ci(deltas, seed=2)
    assert a.mean == pytest.approx(b.mean)
    assert (a.low, a.high) != (b.low, b.high)


def test_bootstrap_interval_brackets_the_mean():
    deltas = [0.1, 0.2, 0.3, -0.1, 0.25, 0.05]
    interval = paired_bootstrap_ci(deltas, seed=0)
    assert interval.mean == pytest.approx(sum(deltas) / len(deltas))
    assert interval.low <= interval.mean <= interval.high


def test_bootstrap_single_delta_is_degenerate():
    assert tuple(paired_bootstrap_ci([0.4], seed=0)) == (0.4, 0.4, 0.4)


def test_bootstrap_rejects_bad_arguments():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], iterations=0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], confidence=1.0)


def test_consistent_improvement_is_significant_and_zero_mean_is_not():
    improved = compare_metric(
        "ndcg@5",
        [QueryDelta(f"q{i}", 0.5, 0.5 + d) for i, d in enumerate([0.2, 0.3, 0.25, 0.4, 0.35, 0.3])],
        seed=0,
    )
    assert improved.significant and improved.verdict == "improved"
    assert improved.wins == 6 and improved.losses == 0 and improved.ties == 0

    balanced_deltas = [-0.2, 0.2, -0.1, 0.1, 0.0, 0.0]
    flat = compare_metric(
        "hit@1",
        [QueryDelta(f"q{i}", 0.5, 0.5 + d) for i, d in enumerate(balanced_deltas)],
        seed=0,
    )
    assert flat.ci_low < 0.0 < flat.ci_high
    assert not flat.significant
    assert flat.verdict == "no significant change"
    assert (flat.wins, flat.losses, flat.ties) == (2, 2, 2)


def test_compare_metric_requires_pairs():
    with pytest.raises(ValueError):
        compare_metric("mrr", [])


# ---------------------------------------------------------------- run comparison


def _run(values):
    return {qid: {"hit@1": v, "ndcg@3": v / 2} for qid, v in values.items()}


def test_compare_runs_scores_shared_queries_and_reports_unmatched_ones():
    baseline = _run({"q1": 0.0, "q2": 1.0, "q3": 1.0, "only-base": 0.0})
    candidate = _run({"q1": 1.0, "q2": 1.0, "q3": 0.0, "only-cand": 1.0})
    comparison = compare_runs(baseline, candidate, baseline_name="v1", candidate_name="v2", seed=3)
    assert comparison.shared_queries == ("q1", "q2", "q3")
    assert comparison.only_in_baseline == ("only-base",)
    assert comparison.only_in_candidate == ("only-cand",)
    hit = comparison.metrics["hit@1"]
    assert hit.query_count == 3
    assert hit.mean_delta == pytest.approx(0.0)
    assert (hit.wins, hit.losses, hit.ties) == (1, 1, 1)
    assert hit.baseline_mean == pytest.approx(2 / 3)
    assert {d.query_id for d in hit.deltas} == {"q1", "q2", "q3"}
    assert comparison.metric_names == ["hit@1", "ndcg@3"]


def test_compare_runs_is_reproducible_with_a_seed():
    baseline = _run({f"q{i}": (i % 2) * 1.0 for i in range(12)})
    candidate = _run({f"q{i}": ((i + 1) % 3) * 0.5 for i in range(12)})
    first = compare_runs(baseline, candidate, seed=11)
    second = compare_runs(baseline, candidate, seed=11)
    assert first.metrics["hit@1"].ci_low == second.metrics["hit@1"].ci_low
    assert first.metrics["hit@1"].ci_high == second.metrics["hit@1"].ci_high


def test_compare_runs_metric_selection_and_validation():
    baseline = _run({"q1": 0.5, "q2": 0.2})
    candidate = _run({"q1": 0.6, "q2": 0.1})
    only_hit = compare_runs(baseline, candidate, metrics=["hit@1"], seed=0)
    assert only_hit.metric_names == ["hit@1"]
    with pytest.raises(ValueError):
        compare_runs(baseline, candidate, metrics=["recall@9"], seed=0)


def test_compare_runs_without_shared_queries_is_empty_not_an_error():
    comparison = compare_runs(_run({"a": 1.0}), _run({"b": 1.0}))
    assert comparison.shared_queries == ()
    assert comparison.metrics == {}
    assert comparison.only_in_baseline == ("a",)
    assert comparison.only_in_candidate == ("b",)


# ---------------------------------------------------------------- reports


def test_markdown_table_escapes_pipes_and_formats_values():
    table = markdown_table(
        ["Name", "Value", "Flag", "Missing"],
        [["a|b", 0.123456, True, None], ["plain", float("nan"), False, 7]],
        digits=2,
    )
    lines = table.splitlines()
    assert lines[0] == "| Name | Value | Flag | Missing |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert lines[2] == "| a\\|b | 0.12 | yes | - |"
    assert lines[3] == "| plain | - | no | 7 |"


def test_markdown_table_rejects_ragged_rows_and_empty_headers():
    with pytest.raises(ValueError):
        markdown_table(["A", "B"], [["only one"]])
    with pytest.raises(ValueError):
        markdown_table([], [])


def test_display_and_sort_helpers():
    assert display_name("precision@3") == "P@3"
    assert display_name("ndcg@10") == "nDCG@10"
    assert display_name("reciprocal_rank") == "RR / MRR"
    assert display_name("custom_metric") == "custom_metric"
    ordered = sorted(
        ["ndcg@10", "precision@5", "hit@1", "precision@1", "average_precision", "zeta"],
        key=metric_sort_key,
    )
    assert ordered == ["precision@1", "precision@5", "hit@1", "ndcg@10", "average_precision", "zeta"]
    assert format_value(0.5, 3) == "0.500"


def test_render_run_report_includes_aggregate_and_per_query_tables():
    text = render_run_report(
        "baseline-v1",
        {"hit@1": 0.5, "ndcg@3": 0.75},
        per_query={"q1": {"hit@1": 1.0, "ndcg@3": 1.0}, "q2": {"hit@1": 0.0, "ndcg@3": 0.5}},
        digits=2,
    )
    assert text.startswith("## Run: baseline-v1")
    assert "| Hit@1 | 0.50 |" in text
    assert "### Per query" in text
    assert "| q2 | 0.00 | 0.50 |" in text


def test_render_run_report_handles_no_queries():
    assert "No queries were evaluated" in render_run_report("empty", {})


def test_render_comparison_shows_summary_and_worst_regressions():
    baseline = _run({"q1": 1.0, "q2": 1.0, "q3": 0.0, "q4": 1.0})
    candidate = _run({"q1": 0.0, "q2": 0.0, "q3": 1.0, "q4": 1.0})
    comparison = compare_runs(baseline, candidate, baseline_name="old", candidate_name="new", seed=0)
    text = render_comparison(comparison, worst_n=1)
    assert text.startswith("## Comparison: old vs new")
    assert "Shared queries: 4." in text
    assert "95% CI" in text
    assert "### Largest regressions: Hit@1" in text
    assert "| q1 |" in text
    assert "| q2 |" not in text  # only the single worst regression is listed


def test_render_comparison_without_regressions_and_validation():
    baseline = _run({"q1": 0.0, "q2": 0.0})
    candidate = _run({"q1": 1.0, "q2": 1.0})
    comparison = compare_runs(baseline, candidate, seed=0)
    text = render_comparison(comparison)
    assert "Largest regressions" not in text
    with pytest.raises(ValueError):
        render_comparison(comparison, worst_n=0)


def test_render_comparison_with_no_shared_queries_says_so():
    comparison = compare_runs(_run({"a": 1.0}), _run({"b": 1.0}))
    assert "No shared queries to compare" in render_comparison(comparison)


# ---------------------------------------------------------------- additional coverage


def test_normalise_ks_sorts_and_deduplicates():
    assert normalise_ks([10, 1, 5, 1]) == (1, 5, 10)


def test_aggregate_accepts_a_plain_iterable_of_query_metrics():
    metrics = [
        evaluate_query("q1", ["a"], {"a": 1}, ks=[1]),
        evaluate_query("q2", ["b"], {"a": 1}, ks=[1]),
    ]
    summary = aggregate(metrics)
    assert summary["hit@1"] == pytest.approx(0.5)
    assert summary["average_precision"] == pytest.approx(0.5)


def test_evaluate_query_uses_the_requested_gain_mode():
    grades = {"a": 3, "b": 1}
    ranking = ["b", "a"]
    exp_value = evaluate_query("q", ranking, grades, ks=[2], gain="exp").ndcg[2]
    lin_value = evaluate_query("q", ranking, grades, ks=[2], gain="linear").ndcg[2]
    assert exp_value != pytest.approx(lin_value)
    expected_linear = (1 / math.log2(2) + 3 / math.log2(3)) / (3 / math.log2(2) + 1 / math.log2(3))
    assert lin_value == pytest.approx(expected_linear)


def test_mapping_relevance_ignores_zero_grades_for_precision_and_recall():
    grades = {"a": 0.0, "b": 2.0}
    assert precision_at_k(["a", "b"], grades, 2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b"], grades, 2) == 1.0


def test_mrr_agrees_with_the_evaluation_harness():
    from eval.metrics import mean_reciprocal_rank as harness_mrr

    run = {"q1": ["a", "b"], "q2": ["x", "a"]}
    qrels = {"q1": {"b": 1}, "q2": {"a": 1}}
    flags = [[False, True], [False, True]]
    summary = aggregate(evaluate_run(run, qrels, ks=[1]))
    assert summary["reciprocal_rank"] == pytest.approx(harness_mrr(flags))


def test_query_delta_and_single_metric_comparison_helpers():
    row = QueryDelta("q", baseline=0.25, candidate=0.75)
    assert row.delta == pytest.approx(0.5)
    comparison = compare_metric("ndcg@5", [row], seed=0)
    assert comparison.query_count == 1
    assert comparison.mean_delta == pytest.approx(0.5)
    assert comparison.ci_low == comparison.ci_high == pytest.approx(0.5)
    assert comparison.significant and comparison.verdict == "improved"
    assert comparison.deltas == (row,)


def test_run_comparison_keeps_requested_metric_order():
    comparison = compare_runs(_run({"q1": 0.1}), _run({"q1": 0.2}), metrics=["ndcg@3", "hit@1"], seed=0)
    assert comparison.metric_names == ["ndcg@3", "hit@1"]


def test_render_run_report_without_per_query_has_no_second_table():
    text = render_run_report("solo", {"precision@1": 0.9})
    assert "### Per query" not in text
    assert "| P@1 | 0.9000 |" in text


def test_format_value_handles_ints_strings_and_precision():
    assert format_value(3) == "3"
    assert format_value("text") == "text"
    assert format_value(1.23456, digits=1) == "1.2"
