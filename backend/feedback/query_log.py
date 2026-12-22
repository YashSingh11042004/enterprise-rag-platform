"""Structured query log with latency percentiles and token totals, backed by SQLite.

Every answered query is recorded with its latency in milliseconds, the number of
input and output tokens the model reported, a status and the answer id it
produced. ``latency_summary`` reports the nearest-rank percentiles p50, p90, p95
and p99, plus a histogram over fixed latency buckets.

Nearest-rank percentile: for a percentile ``p`` and ``n`` sorted values, the
result is the value at 1-based rank ``ceil(p * n / 100)``. The method always
returns an observed value and never interpolates between two of them.
"""
from __future__ import annotations

import bisect
import logging
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from feedback.store import normalize_query

logger = logging.getLogger(__name__)

PERCENTILES: tuple[int, ...] = (50, 90, 95, 99)
LATENCY_EDGES_MS: tuple[float, ...] = (50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0)
STATUSES: tuple[str, ...] = ("ok", "error")
MAX_QUERY_CHARS = 2000

Clock = Callable[[], float]

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    latency_ms REAL NOT NULL CHECK (latency_ms >= 0),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    status TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    answer_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_query_log_created ON query_log (created_at);
CREATE INDEX IF NOT EXISTS ix_query_log_query ON query_log (query_norm);
"""


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile of already sorted values.

    Raises ``ValueError`` for an empty sequence or a percentile outside (0, 100].
    """
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sequence")
    if not 0.0 < percentile <= 100.0:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    n = len(sorted_values)
    rank = math.ceil(percentile * n / 100.0)
    rank = max(1, min(n, rank))
    return float(sorted_values[rank - 1])


def percentiles(values: Iterable[float], levels: Sequence[float] = PERCENTILES) -> dict[float, float | None]:
    """Nearest-rank percentiles for each level. Every value is None when ``values`` is empty."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {level: None for level in levels}
    return {level: nearest_rank(ordered, level) for level in levels}


def latency_histogram(
    values: Iterable[float],
    edges: Sequence[float] = LATENCY_EDGES_MS,
) -> tuple[tuple[str, int], ...]:
    """Count values per bucket. Edges must be positive and strictly increasing.

    With edges ``(50, 100)`` the buckets are ``<50ms``, ``50-100ms`` and
    ``>=100ms``. A value exactly on an edge falls in the bucket above it.
    """
    if not edges:
        raise ValueError("at least one bucket edge is required")
    if any(e <= 0 for e in edges) or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("bucket edges must be positive and strictly increasing")
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect.bisect_right(edges, float(value))] += 1
    labels = [f"<{_fmt(edges[0])}ms"]
    labels.extend(f"{_fmt(a)}-{_fmt(b)}ms" for a, b in zip(edges, edges[1:]))
    labels.append(f">={_fmt(edges[-1])}ms")
    return tuple(zip(labels, counts))


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


@dataclass(frozen=True)
class LatencySummary:
    """Latency statistics for a set of logged queries.

    Percentile and mean fields are None when there are no entries.
    """

    count: int
    mean_ms: float | None
    min_ms: float | None
    max_ms: float | None
    p50_ms: float | None
    p90_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    histogram: tuple[tuple[str, int], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Plain-dict form for JSON responses and logs."""
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "histogram": [{"bucket": label, "count": n} for label, n in self.histogram],
        }


@dataclass(frozen=True)
class QueryLogEntry:
    """One logged query."""

    id: int
    query: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    status: str
    answer_id: str | None
    created_at: float

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens


class QueryLog:
    """Append-only log of answered queries.

    Parameters
    ----------
    path:
        Database file path, or ``":memory:"``.
    clock:
        Callable returning epoch seconds. Defaults to ``time.time``.
    """

    def __init__(self, path: str = ":memory:", clock: Clock = time.time) -> None:
        self.path = path
        self._clock = clock
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def __enter__(self) -> QueryLog:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def record(
        self,
        query: str,
        latency_ms: float,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        status: str = "ok",
        answer_id: str | None = None,
    ) -> QueryLogEntry:
        """Log one query and return the stored entry.

        Raises ``ValueError`` for an empty or over-long query, a negative or
        non-finite latency, negative token counts or an unknown status.
        """
        clean = query.strip()
        if not clean:
            raise ValueError("query must not be empty")
        if len(clean) > MAX_QUERY_CHARS:
            raise ValueError(f"query is longer than {MAX_QUERY_CHARS} characters")
        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite, non-negative number, got {latency_ms}")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must not be negative")
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        created_at = self._clock()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO query_log (query, query_norm, latency_ms, input_tokens, output_tokens, "
                "status, answer_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (clean, normalize_query(clean), float(latency_ms), int(input_tokens),
                 int(output_tokens), status, answer_id, created_at),
            )
            new_id = int(cursor.lastrowid)
        logger.debug("logged query %d with latency %.1f ms", new_id, latency_ms)
        return QueryLogEntry(
            id=new_id,
            query=clean,
            latency_ms=float(latency_ms),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            status=status,
            answer_id=answer_id,
            created_at=created_at,
        )

    def entries(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[QueryLogEntry]:
        """Logged queries in chronological order, optionally filtered."""
        where, params = self._where(since, until, status)
        sql = f"SELECT * FROM query_log {where} ORDER BY created_at, id"
        if limit is not None:
            if limit < 1:
                raise ValueError(f"limit must be at least 1, got {limit}")
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            QueryLogEntry(
                id=int(row["id"]),
                query=str(row["query"]),
                latency_ms=float(row["latency_ms"]),
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                status=str(row["status"]),
                answer_id=row["answer_id"],
                created_at=float(row["created_at"]),
            )
            for row in rows
        ]

    def latency_summary(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        status: str | None = None,
        edges_ms: Sequence[float] = LATENCY_EDGES_MS,
    ) -> LatencySummary:
        """Count, mean, min, max, p50, p90, p95, p99 and a bucket histogram of latencies."""
        latencies = [entry.latency_ms for entry in self.entries(since=since, until=until, status=status)]
        if not latencies:
            return LatencySummary(0, None, None, None, None, None, None, None, ())
        ordered = sorted(latencies)
        levels = percentiles(ordered, PERCENTILES)
        return LatencySummary(
            count=len(ordered),
            mean_ms=sum(ordered) / len(ordered),
            min_ms=ordered[0],
            max_ms=ordered[-1],
            p50_ms=levels[50],
            p90_ms=levels[90],
            p95_ms=levels[95],
            p99_ms=levels[99],
            histogram=latency_histogram(ordered, edges_ms),
        )

    def token_totals(self, *, since: float | None = None, until: float | None = None) -> tuple[int, int]:
        """Total ``(input_tokens, output_tokens)`` over the window."""
        where, params = self._where(since, until, None)
        with self._lock:
            row = self._conn.execute(
                f"SELECT COALESCE(SUM(input_tokens), 0) AS i, COALESCE(SUM(output_tokens), 0) AS o "
                f"FROM query_log {where}",
                params,
            ).fetchone()
        return int(row["i"]), int(row["o"])

    def frequent_queries(self, *, min_count: int = 2, limit: int = 10) -> list[tuple[str, int]]:
        """Normalised queries logged at least ``min_count`` times, most frequent first."""
        if min_count < 1 or limit < 1:
            raise ValueError("min_count and limit must be at least 1")
        with self._lock:
            rows = self._conn.execute(
                "SELECT query_norm, COUNT(*) AS n FROM query_log GROUP BY query_norm "
                "HAVING COUNT(*) >= ? ORDER BY n DESC, query_norm ASC LIMIT ?",
                (min_count, limit),
            ).fetchall()
        return [(str(row["query_norm"]), int(row["n"])) for row in rows]

    @staticmethod
    def _where(
        since: float | None,
        until: float | None,
        status: str | None,
    ) -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at < ?")
            params.append(float(until))
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params

