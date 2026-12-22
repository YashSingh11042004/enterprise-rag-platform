"""Tests for backend/feedback: the SQLite feedback store, analytics, and the structured query log."""
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timezone

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from feedback.analytics import FeedbackAnalytics  # noqa: E402
from feedback.query_log import (  # noqa: E402
    QueryLog,
    latency_histogram,
    nearest_rank,
    percentiles,
)
from feedback.store import (  # noqa: E402
    FeedbackStore,
    Rating,
    coerce_rating,
    normalize_query,
)


class FakeClock:
    """Epoch clock that only moves when told to."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def set(self, value: float) -> None:
        self.now = value

    def advance(self, seconds: float) -> None:
        self.now += seconds


def utc(year, month, day, hour=12):
    return datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(clock):
    with FeedbackStore(":memory:", clock=clock) as handle:
        yield handle


# ---------------------------------------------------------------- store: create and read


def test_create_and_get_round_trip(store, clock):
    record = store.create(
        "  How do I  reset my password? ",
        "ans-1",
        "up",
        source_ids=["guide.pdf#p3", "faq.pdf#p1", "guide.pdf#p3", "  "],
        comment="  Clear answer  ",
    )
    assert record.id >= 1
    assert record.query == "How do I  reset my password?"
    assert record.query_norm == "how do i reset my password?"
    assert record.rating is Rating.UP and record.is_positive
    assert record.source_ids == ("guide.pdf#p3", "faq.pdf#p1")
    assert record.comment == "Clear answer"
    assert record.created_at == clock.now

    fetched = store.get(record.id)
    assert fetched == record
    assert store.get(9999) is None


def test_blank_comment_is_stored_as_none(store):
    record = store.create("question?", "a1", Rating.DOWN, comment="   ")
    assert record.comment is None
    assert store.get(record.id).comment is None
    assert record.rating is Rating.DOWN and not record.is_positive


def test_rating_strings_are_case_insensitive_and_validated():
    assert coerce_rating("UP") is Rating.UP
    assert coerce_rating(" down ") is Rating.DOWN
    assert coerce_rating(Rating.UP) is Rating.UP
    with pytest.raises(ValueError):
        coerce_rating("meh")


@pytest.mark.parametrize("kwargs", [
    {"query": "   ", "answer_id": "a", "rating": "up"},
    {"query": "x" * 2001, "answer_id": "a", "rating": "up"},
    {"query": "ok", "answer_id": "  ", "rating": "up"},
    {"query": "ok", "answer_id": "a" * 201, "rating": "up"},
    {"query": "ok", "answer_id": "a", "rating": "sideways"},
    {"query": "ok", "answer_id": "a", "rating": "up", "comment": "c" * 2001},
])
def test_create_rejects_invalid_input(store, kwargs):
    with pytest.raises(ValueError):
        store.create(**kwargs)
    assert store.count() == 0


def test_normalize_query_collapses_case_and_whitespace():
    assert normalize_query("  Hello\t  WORLD ") == "hello world"


# ---------------------------------------------------------------- store: filtering


@pytest.fixture
def populated(store, clock):
    """Five feedback rows spread over three days, with overlapping sources and queries."""
    rows = [
        (utc(2024, 1, 1), "Refund policy?", "a1", "down", ["policy.pdf"]),
        (utc(2024, 1, 1, 18), "refund policy?", "a2", "up", ["policy.pdf", "faq.pdf"]),
        (utc(2024, 1, 2), "Shipping times", "a3", "up", ["shipping.pdf"]),
        (utc(2024, 1, 2, 9), "Refund policy?", "a1", "down", ["policy.pdf"]),
        (utc(2024, 1, 3), "Office hours", "a4", "up", []),
    ]
    created = []
    for timestamp, query, answer, rating, sources in rows:
        clock.set(timestamp)
        created.append(store.create(query, answer, rating, source_ids=sources))
    return created


def test_search_by_rating_and_query_is_normalised(store, populated):
    downs = store.search(rating="down")
    assert {r.answer_id for r in downs} == {"a1"}
    refund = store.search(query="  REFUND   policy? ")
    assert len(refund) == 3
    assert store.count(query="refund policy?", rating=Rating.UP) == 1


def test_search_by_answer_and_source(store, populated):
    assert store.count(answer_id="a1") == 2
    assert {r.answer_id for r in store.search(source_id="faq.pdf")} == {"a2"}
    assert store.search(source_id="policy.pdf") and store.count(source_id="missing.pdf") == 0


def test_search_window_is_start_inclusive_and_end_exclusive(store, populated):
    window = store.search(since=utc(2024, 1, 2, 0), until=utc(2024, 1, 3, 0), newest_first=False)
    assert [r.answer_id for r in window] == ["a1", "a3"]
    assert store.count(since=utc(2024, 1, 3)) == 1


def test_search_paging_and_ordering(store, populated):
    # Chronological order is a1 (Jan 1), a2, a1 (Jan 2 09:00), a3, a4; newest first reverses it.
    newest = store.search(limit=2, offset=1)
    assert [r.answer_id for r in newest] == ["a3", "a1"]
    assert [r.created_at for r in newest] == [utc(2024, 1, 2, 12), utc(2024, 1, 2, 9)]
    oldest_first = store.search(newest_first=False, limit=2)
    assert oldest_first[0].created_at <= oldest_first[1].created_at
    tail = store.search(offset=3)
    assert len(tail) == 2
    assert store.search(newest_first=True)[0].created_at >= store.search(newest_first=True)[-1].created_at


def test_search_rejects_bad_paging(store):
    with pytest.raises(ValueError):
        store.search(limit=0)
    with pytest.raises(ValueError):
        store.search(offset=-1)


def test_combined_filters_intersect(store, populated):
    matches = store.search(rating="up", source_id="policy.pdf")
    assert [r.answer_id for r in matches] == ["a2"]
    assert store.count(rating="down", since=utc(2024, 1, 2, 0)) == 1


def test_sources_are_loaded_for_every_returned_row(store, populated):
    by_answer = {r.answer_id: r.source_ids for r in store.search(newest_first=False)}
    assert by_answer["a2"] == ("policy.pdf", "faq.pdf")
    assert by_answer["a4"] == ()


# ---------------------------------------------------------------- store: deletion and persistence


def test_delete_removes_record_and_its_source_links(store, populated):
    target = populated[1]
    assert store.delete(target.id) is True
    assert store.delete(target.id) is False
    assert store.get(target.id) is None
    assert store.count(source_id="faq.pdf") == 0


def test_delete_before_removes_older_rows_only(store, populated):
    removed = store.delete_before(utc(2024, 1, 2, 0))
    assert removed == 2
    assert store.count() == 3


def test_store_persists_to_disk_and_reopens(tmp_path, clock):
    db_path = tmp_path / "feedback.sqlite3"
    with FeedbackStore(str(db_path), clock=clock) as first:
        saved = first.create("persisted question", "ans", "up", source_ids=["s1"])
    reopened = FeedbackStore(str(db_path))
    try:
        loaded = reopened.get(saved.id)
        assert loaded is not None
        assert loaded.source_ids == ("s1",)
        assert reopened.count() == 1
    finally:
        reopened.close()


def test_schema_rejects_invalid_rating_written_directly(store):
    with pytest.raises(sqlite3.IntegrityError):
        with store._conn:
            store._conn.execute(
                "INSERT INTO feedback (query, query_norm, answer_id, rating, comment, created_at) "
                "VALUES ('q', 'q', 'a', 'meh', NULL, 0)"
            )


# ---------------------------------------------------------------- analytics


def test_satisfaction_rate_and_totals(store, populated):
    analytics = FeedbackAnalytics(store)
    totals = analytics.totals()
    assert (totals.total, totals.up, totals.down) == (5, 3, 2)
    assert totals.satisfaction == pytest.approx(0.6)
    assert totals.distinct_queries == 3
    assert totals.distinct_answers == 4
    assert analytics.satisfaction_rate(since=utc(2024, 1, 2, 0)) == pytest.approx(2 / 3)


def test_satisfaction_is_none_without_ratings(store):
    analytics = FeedbackAnalytics(store)
    assert analytics.satisfaction_rate() is None
    assert analytics.totals().satisfaction is None
    assert analytics.top_negative_queries() == []
    assert analytics.daily_trend() == []
    assert analytics.frequent_poor_queries(min_asked=1) == []


def test_top_negative_queries_ranks_by_down_votes(store, populated):
    top = FeedbackAnalytics(store).top_negative_queries()
    assert [stat.query for stat in top] == ["refund policy?"]
    assert top[0].down == 2 and top[0].total == 3 and top[0].satisfaction == pytest.approx(1 / 3)
    assert all(stat.down > 0 for stat in top)


def test_top_negative_queries_tie_breaks_and_limit(store, clock):
    rows = [("alpha?", "down"), ("beta?", "down"), ("beta?", "up"), ("gamma?", "up")]
    for index, (query, rating) in enumerate(rows):
        clock.set(utc(2024, 2, 1) + index)
        store.create(query, f"ans-{index}", rating)
    analytics = FeedbackAnalytics(store)
    # Both have one down-vote; beta has more total ratings, so it ranks first.
    assert [s.query for s in analytics.top_negative_queries()] == ["beta?", "alpha?"]
    assert [s.query for s in analytics.top_negative_queries(limit=1)] == ["beta?"]
    with pytest.raises(ValueError):
        analytics.top_negative_queries(limit=0)


def test_daily_trend_groups_by_utc_day(store, populated):
    trend = FeedbackAnalytics(store).daily_trend()
    assert [p.day for p in trend] == ["2024-01-01", "2024-01-02", "2024-01-03"]
    first_day = trend[0]
    assert (first_day.total, first_day.up, first_day.down) == (2, 1, 1)
    assert first_day.satisfaction == pytest.approx(0.5)
    assert trend[2].satisfaction == 1.0


def test_frequent_poor_queries_thresholds(store, clock):
    plan = {
        "refund?": ["down", "down", "down", "up"],   # 4 asked, 25% satisfied
        "hours?": ["down", "down", "up"],            # 3 asked, 33% satisfied
        "fees?": ["up", "up", "up", "down"],         # 75% satisfied, never poor
        "rare?": ["down"],                           # asked once
    }
    counter = 0
    for query, ratings in plan.items():
        for rating in ratings:
            clock.set(utc(2024, 3, 1) + counter)
            store.create(query, f"ans-{counter}", rating)
            counter += 1
    analytics = FeedbackAnalytics(store)
    poor = analytics.frequent_poor_queries(min_asked=3, max_satisfaction=0.5)
    assert [p.query for p in poor] == ["refund?", "hours?"]
    assert poor[0].asked == 4 and poor[0].down == 3
    assert poor[0].satisfaction == pytest.approx(0.25)
    assert analytics.frequent_poor_queries(min_asked=5) == []
    strict = analytics.frequent_poor_queries(min_asked=1, max_satisfaction=0.3, limit=5)
    assert [p.query for p in strict] == ["rare?", "refund?"]
    assert [p.query for p in analytics.frequent_poor_queries(min_asked=1, max_satisfaction=0.3, limit=1)] == [
        "rare?"
    ]


def test_analytics_validation(store):
    analytics = FeedbackAnalytics(store)
    with pytest.raises(ValueError):
        analytics.frequent_poor_queries(min_asked=0)
    with pytest.raises(ValueError):
        analytics.frequent_poor_queries(max_satisfaction=1.5)
    with pytest.raises(ValueError):
        analytics.totals(since=10, until=5)


# ---------------------------------------------------------------- percentiles


def test_nearest_rank_on_a_small_list():
    values = [15, 20, 35, 40, 50]
    assert nearest_rank(values, 30) == 20
    assert nearest_rank(values, 40) == 20
    assert nearest_rank(values, 50) == 35
    assert nearest_rank(values, 90) == 50
    assert nearest_rank(values, 100) == 50
    assert nearest_rank(values, 0.5) == 15


def test_nearest_rank_percentile_levels_on_ten_values():
    values = list(range(1, 11))
    assert percentiles(values) == {50: 5.0, 90: 9.0, 95: 10.0, 99: 10.0}


def test_nearest_rank_rejects_bad_input():
    with pytest.raises(ValueError):
        nearest_rank([], 50)
    with pytest.raises(ValueError):
        nearest_rank([1, 2], 0)
    with pytest.raises(ValueError):
        nearest_rank([1, 2], 101)


def test_percentiles_of_empty_input_are_none():
    assert percentiles([]) == {50: None, 90: None, 95: None, 99: None}


def test_latency_histogram_buckets_and_edges_are_inclusive_below():
    histogram = latency_histogram([10, 50, 99, 100, 500], edges=(50, 100))
    assert histogram == (("<50ms", 1), ("50-100ms", 2), (">=100ms", 2))
    assert sum(count for _, count in histogram) == 5


@pytest.mark.parametrize("edges", [(), (100, 50), (0, 10), (10, 10)])
def test_latency_histogram_rejects_bad_edges(edges):
    with pytest.raises(ValueError):
        latency_histogram([1.0], edges=edges)


# ---------------------------------------------------------------- query log


@pytest.fixture
def log(clock):
    with QueryLog(":memory:", clock=clock) as handle:
        yield handle


def test_record_returns_entry_with_totals(log, clock):
    entry = log.record("  What is   the leave policy? ", 120.5, input_tokens=300,
                       output_tokens=80, answer_id="ans-9")
    assert entry.query == "What is   the leave policy?"
    assert entry.total_tokens == 380
    assert entry.status == "ok" and entry.answer_id == "ans-9"
    assert entry.created_at == clock.now


@pytest.mark.parametrize("kwargs", [
    {"query": " ", "latency_ms": 1.0},
    {"query": "q", "latency_ms": -1.0},
    {"query": "q", "latency_ms": float("nan")},
    {"query": "q", "latency_ms": float("inf")},
    {"query": "q", "latency_ms": 1.0, "input_tokens": -1},
    {"query": "q", "latency_ms": 1.0, "output_tokens": -5},
    {"query": "q", "latency_ms": 1.0, "status": "timeout"},
    {"query": "x" * 2001, "latency_ms": 1.0},
])
def test_record_rejects_invalid_entries(log, kwargs):
    with pytest.raises(ValueError):
        log.record(**kwargs)
    assert log.entries() == []


def test_latency_summary_percentiles_and_histogram(log, clock):
    latencies = [40, 60, 90, 120, 200, 260, 480, 900, 1500, 4000]
    for index, latency in enumerate(latencies):
        clock.set(1_000 + index)
        log.record(f"question {index}", float(latency), input_tokens=10, output_tokens=5)
    summary = log.latency_summary()
    assert summary.count == 10
    assert summary.min_ms == 40 and summary.max_ms == 4000
    assert summary.mean_ms == pytest.approx(sum(latencies) / 10)
    assert summary.p50_ms == 200
    assert summary.p90_ms == 1500
    assert summary.p95_ms == 4000
    assert summary.p99_ms == 4000
    assert sum(count for _, count in summary.histogram) == 10
    dumped = summary.to_dict()
    assert json.dumps(dumped)  # serialisable
    assert dumped["histogram"][0] == {"bucket": "<50ms", "count": 1}


def test_latency_summary_empty_log_has_none_fields(log):
    summary = log.latency_summary()
    assert summary.count == 0
    assert summary.p50_ms is None and summary.mean_ms is None and summary.histogram == ()


def test_latency_summary_respects_window_and_status(log, clock):
    clock.set(100)
    log.record("early", 10.0)
    clock.set(200)
    log.record("late ok", 20.0)
    log.record("late failed", 999.0, status="error")
    clock.set(300)
    assert log.latency_summary(since=150, status="ok").count == 1
    assert log.latency_summary(until=150).count == 1
    assert log.latency_summary(since=150).count == 2
    with pytest.raises(ValueError):
        log.latency_summary(status="weird")


def test_token_totals_sum_inside_window(log, clock):
    clock.set(10)
    log.record("a question", 5.0, input_tokens=100, output_tokens=20)
    clock.set(20)
    log.record("b question", 5.0, input_tokens=50, output_tokens=5)
    assert log.token_totals() == (150, 25)
    assert log.token_totals(since=15) == (50, 5)
    assert log.token_totals(until=5) == (0, 0)


def test_entries_are_chronological_and_limited(log, clock):
    for index in range(4):
        clock.set(500 - index)
        log.record(f"query {index}", float(index))
    entries = log.entries()
    assert [e.created_at for e in entries] == sorted(e.created_at for e in entries)
    assert len(log.entries(limit=2)) == 2
    with pytest.raises(ValueError):
        log.entries(limit=0)


def test_frequent_queries_group_normalised_text(log, clock):
    for text in ["Leave policy?", "leave   POLICY?", "leave policy?", "holidays?"]:
        log.record(text, 10.0)
    assert log.frequent_queries(min_count=2) == [("leave policy?", 3)]
    assert log.frequent_queries(min_count=1, limit=5) == [("leave policy?", 3), ("holidays?", 1)]
    with pytest.raises(ValueError):
        log.frequent_queries(min_count=0)


def test_query_log_latency_values_are_finite_and_non_negative(log):
    entry = log.record("zero latency is allowed", 0.0)
    assert entry.latency_ms == 0.0
    assert math.isfinite(log.latency_summary().mean_ms)


# ---------------------------------------------------------------- additional coverage


def test_search_offset_without_limit_skips_leading_rows(store, populated):
    everything = store.search()
    assert [r.id for r in store.search(offset=2)] == [r.id for r in everything[2:]]


def test_query_stats_are_sorted_and_empty_window_totals_are_safe(store, populated):
    analytics = FeedbackAnalytics(store)
    stats = analytics.query_stats()
    assert [s.query for s in stats] == ["office hours", "refund policy?", "shipping times"]
    refund = stats[1]
    assert (refund.total, refund.up, refund.down) == (3, 1, 2)
    empty = analytics.totals(since=utc(2030, 1, 1))
    assert empty.total == 0 and empty.distinct_queries == 0 and empty.satisfaction is None


def test_daily_trend_respects_the_window(store, populated):
    trend = FeedbackAnalytics(store).daily_trend(since=utc(2024, 1, 2, 0))
    assert [p.day for p in trend] == ["2024-01-02", "2024-01-03"]
    assert trend[0].down == 1 and trend[0].satisfaction == pytest.approx(0.5)


def test_latency_summary_with_custom_edges_and_to_dict(log, clock):
    for index, latency in enumerate([5.0, 15.0, 25.0]):
        clock.set(10 + index)
        log.record(f"q{index}", latency)
    summary = log.latency_summary(edges_ms=[10.0, 20.0])
    assert summary.histogram == (("<10ms", 1), ("10-20ms", 1), (">=20ms", 1))
    assert summary.p50_ms == 15.0
    assert summary.to_dict()["count"] == 3


def test_entries_filter_by_status_and_expose_answer_id(log, clock):
    clock.set(1)
    log.record("works", 10.0, answer_id="ans-1")
    clock.set(2)
    log.record("breaks", 50.0, status="error")
    ok = log.entries(status="ok")
    assert [e.query for e in ok] == ["works"] and ok[0].answer_id == "ans-1"
    assert [e.status for e in log.entries(status="error")] == ["error"]
