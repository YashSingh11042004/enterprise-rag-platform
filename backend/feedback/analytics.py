"""Analytics over stored answer feedback.

Provided views:

* ``satisfaction_rate``: share of up-votes among all ratings in a window.
* ``top_negative_queries``: queries with the most down-votes.
* ``daily_trend``: per-day counts and satisfaction in UTC.
* ``frequent_poor_queries``: queries that were rated often but mostly down.

Queries are grouped by their normalised text (lower case, single spaces), and
results display that normalised text. Satisfaction is ``up / total``. It is
None where there are no ratings, so an empty window never divides by zero.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from feedback.store import FeedbackRecord, FeedbackStore, Rating


@dataclass(frozen=True)
class QueryStat:
    """Feedback totals for one normalised query."""

    query: str
    total: int
    up: int
    down: int

    @property
    def satisfaction(self) -> float | None:
        """Share of up-votes, or None when the query has no ratings."""
        return self.up / self.total if self.total else None


@dataclass(frozen=True)
class DailyPoint:
    """Feedback totals for one UTC calendar day (``YYYY-MM-DD``)."""

    day: str
    total: int
    up: int
    down: int

    @property
    def satisfaction(self) -> float | None:
        """Share of up-votes that day, or None when there were no ratings."""
        return self.up / self.total if self.total else None


@dataclass(frozen=True)
class PoorlyRatedQuery:
    """A query that was asked often but whose answers were mostly rated down."""

    query: str
    asked: int
    down: int
    satisfaction: float


@dataclass(frozen=True)
class FeedbackTotals:
    """Overall counts for a window of feedback."""

    total: int
    up: int
    down: int
    satisfaction: float | None
    distinct_queries: int
    distinct_answers: int


def _check_window(since: float | None, until: float | None) -> None:
    if since is not None and until is not None and until < since:
        raise ValueError("until must not be earlier than since")


def _check_limit(limit: int) -> None:
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")


class FeedbackAnalytics:
    """Read-only analytics on a ``FeedbackStore``.

    Each method reads the records in its window once and aggregates them in
    Python, which is fine for the volumes a single RAG deployment produces.
    """

    def __init__(self, store: FeedbackStore) -> None:
        self._store = store

    def _records(self, since: float | None, until: float | None) -> list[FeedbackRecord]:
        _check_window(since, until)
        return self._store.search(since=since, until=until, newest_first=False)

    def totals(self, *, since: float | None = None, until: float | None = None) -> FeedbackTotals:
        """Overall counts, distinct queries and distinct answers in the window."""
        records = self._records(since, until)
        up = sum(1 for r in records if r.rating is Rating.UP)
        total = len(records)
        return FeedbackTotals(
            total=total,
            up=up,
            down=total - up,
            satisfaction=up / total if total else None,
            distinct_queries=len({r.query_norm for r in records}),
            distinct_answers=len({r.answer_id for r in records}),
        )

    def satisfaction_rate(self, *, since: float | None = None, until: float | None = None) -> float | None:
        """Up-votes divided by all ratings in the window, or None if there are none."""
        return self.totals(since=since, until=until).satisfaction

    def query_stats(self, *, since: float | None = None, until: float | None = None) -> list[QueryStat]:
        """Per-query totals, sorted by query text."""
        grouped = self._group_by_query(self._records(since, until))
        return [grouped[query] for query in sorted(grouped)]

    def top_negative_queries(
        self,
        *,
        limit: int = 10,
        since: float | None = None,
        until: float | None = None,
    ) -> list[QueryStat]:
        """Queries with at least one down-vote, most down-votes first.

        Ties are broken by total ratings (more first) and then by query text.
        """
        _check_limit(limit)
        negatives = [stat for stat in self.query_stats(since=since, until=until) if stat.down > 0]
        negatives.sort(key=lambda s: (-s.down, -s.total, s.query))
        return negatives[:limit]

    def daily_trend(self, *, since: float | None = None, until: float | None = None) -> list[DailyPoint]:
        """Totals per UTC day, oldest first. Days without feedback are omitted."""
        per_day: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for record in self._records(since, until):
            day = datetime.fromtimestamp(record.created_at, tz=timezone.utc).date().isoformat()
            counts = per_day[day]
            counts[0] += 1
            if record.rating is Rating.UP:
                counts[1] += 1
        return [
            DailyPoint(day=day, total=counts[0], up=counts[1], down=counts[0] - counts[1])
            for day, counts in sorted(per_day.items())
        ]

    def frequent_poor_queries(
        self,
        *,
        min_asked: int = 3,
        max_satisfaction: float = 0.5,
        limit: int = 10,
        since: float | None = None,
        until: float | None = None,
    ) -> list[PoorlyRatedQuery]:
        """Queries rated at least ``min_asked`` times whose satisfaction is at most ``max_satisfaction``.

        Results are sorted by satisfaction (worst first), then by how often the
        query was asked, then by text.
        """
        _check_limit(limit)
        if min_asked < 1:
            raise ValueError(f"min_asked must be at least 1, got {min_asked}")
        if not 0.0 <= max_satisfaction <= 1.0:
            raise ValueError(f"max_satisfaction must be in [0, 1], got {max_satisfaction}")
        poor: list[PoorlyRatedQuery] = []
        for stat in self.query_stats(since=since, until=until):
            if stat.total < min_asked or stat.satisfaction is None:
                continue
            if stat.satisfaction <= max_satisfaction:
                poor.append(PoorlyRatedQuery(
                    query=stat.query,
                    asked=stat.total,
                    down=stat.down,
                    satisfaction=stat.satisfaction,
                ))
        poor.sort(key=lambda p: (p.satisfaction, -p.asked, p.query))
        return poor[:limit]

    @staticmethod
    def _group_by_query(records: list[FeedbackRecord]) -> dict[str, QueryStat]:
        counts: dict[str, list[int]] = {}
        for record in records:
            entry = counts.setdefault(record.query_norm, [0, 0])
            entry[0] += 1
            if record.rating is Rating.UP:
                entry[1] += 1
        return {
            query: QueryStat(query=query, total=total, up=up, down=total - up)
            for query, (total, up) in counts.items()
        }
