"""SQLite store for thumbs-up and thumbs-down feedback on generated answers.

Each feedback record keeps the query text, the id of the answer that was rated,
the ids of the source chunks the answer cited, an optional free-text comment and
a creation timestamp. Source ids live in a child table so that "all feedback that
cited source X" is an indexed lookup. Queries are also stored normalised (lower
case, single spaces) so that feedback for the same question phrased with
different capitalisation groups together in analytics.

The store uses the standard library ``sqlite3`` module only. The clock is
injectable, which keeps timestamps predictable in tests.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000
MAX_COMMENT_CHARS = 2000
MAX_ANSWER_ID_CHARS = 200
SQL_CHUNK = 400

Clock = Callable[[], float]

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    answer_id TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_feedback_created ON feedback (created_at);
CREATE INDEX IF NOT EXISTS ix_feedback_query ON feedback (query_norm);
CREATE INDEX IF NOT EXISTS ix_feedback_rating ON feedback (rating);
CREATE INDEX IF NOT EXISTS ix_feedback_answer ON feedback (answer_id);
CREATE TABLE IF NOT EXISTS feedback_sources (
    feedback_id INTEGER NOT NULL REFERENCES feedback (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    PRIMARY KEY (feedback_id, position)
);
CREATE INDEX IF NOT EXISTS ix_feedback_sources_source ON feedback_sources (source_id);
"""


class Rating(str, Enum):
    """Direction of a feedback rating."""

    UP = "up"
    DOWN = "down"


def normalize_query(text: str) -> str:
    """Lower-case ``text``, collapse whitespace and strip the ends."""
    return " ".join(text.lower().split())


def coerce_rating(value: Rating | str) -> Rating:
    """Accept a ``Rating`` or the strings ``"up"`` / ``"down"`` (any case)."""
    if isinstance(value, Rating):
        return value
    try:
        return Rating(str(value).strip().lower())
    except ValueError as exc:
        raise ValueError(f"rating must be 'up' or 'down', got {value!r}") from exc


@dataclass(frozen=True)
class FeedbackRecord:
    """One stored feedback rating."""

    id: int
    query: str
    query_norm: str
    answer_id: str
    rating: Rating
    source_ids: tuple[str, ...]
    comment: str | None
    created_at: float

    @property
    def is_positive(self) -> bool:
        """True for an upvote."""
        return self.rating is Rating.UP


def _unique_labels(values: Iterable[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for value in values:
        label = value.strip()
        if label:
            seen.setdefault(label, None)
    return tuple(seen)


class FeedbackStore:
    """Persistent feedback records backed by SQLite.

    Parameters
    ----------
    path:
        Database file path, or ``":memory:"`` for a transient store.
    clock:
        Callable returning the current time in epoch seconds. Defaults to ``time.time``.
    """

    def __init__(self, path: str = ":memory:", clock: Clock = time.time) -> None:
        self.path = path
        self._clock = clock
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def __enter__(self) -> FeedbackStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the database connection. The store must not be used afterwards."""
        with self._lock:
            self._conn.close()

    def create(
        self,
        query: str,
        answer_id: str,
        rating: Rating | str,
        *,
        source_ids: Iterable[str] = (),
        comment: str | None = None,
    ) -> FeedbackRecord:
        """Store one rating and return the saved record.

        Raises ``ValueError`` for an empty or over-long query, an empty answer id,
        an over-long comment or an unknown rating. Blank comments are stored as
        None, and duplicate source ids are stored once in their first position.
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be empty")
        if len(clean_query) > MAX_QUERY_CHARS:
            raise ValueError(f"query is longer than {MAX_QUERY_CHARS} characters")
        clean_answer = answer_id.strip()
        if not clean_answer:
            raise ValueError("answer_id must not be empty")
        if len(clean_answer) > MAX_ANSWER_ID_CHARS:
            raise ValueError(f"answer_id is longer than {MAX_ANSWER_ID_CHARS} characters")
        clean_comment = comment.strip() if comment is not None else None
        if not clean_comment:
            clean_comment = None
        if clean_comment is not None and len(clean_comment) > MAX_COMMENT_CHARS:
            raise ValueError(f"comment is longer than {MAX_COMMENT_CHARS} characters")
        rating_value = coerce_rating(rating)
        sources = _unique_labels(source_ids)
        created_at = self._clock()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO feedback (query, query_norm, answer_id, rating, comment, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (clean_query, normalize_query(clean_query), clean_answer,
                 rating_value.value, clean_comment, created_at),
            )
            feedback_id = int(cursor.lastrowid)
            self._conn.executemany(
                "INSERT INTO feedback_sources (feedback_id, position, source_id) VALUES (?, ?, ?)",
                [(feedback_id, position, source) for position, source in enumerate(sources)],
            )
        logger.debug("stored %s feedback %d for answer %s", rating_value.value, feedback_id, clean_answer)
        return FeedbackRecord(
            id=feedback_id,
            query=clean_query,
            query_norm=normalize_query(clean_query),
            answer_id=clean_answer,
            rating=rating_value,
            source_ids=sources,
            comment=clean_comment,
            created_at=created_at,
        )

    def get(self, feedback_id: int) -> FeedbackRecord | None:
        """Return the record with ``feedback_id``, or None."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchall()
            if not rows:
                return None
            return self._hydrate(rows)[0]

    def search(
        self,
        *,
        rating: Rating | str | None = None,
        query: str | None = None,
        answer_id: str | None = None,
        source_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int | None = None,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[FeedbackRecord]:
        """Records matching every given filter.

        ``query`` matches the normalised query text exactly. ``since`` is
        inclusive and ``until`` exclusive, both in epoch seconds. ``limit`` and
        ``offset`` page through the results.
        """
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must not be negative, got {offset}")
        where, params = self._filters(rating, query, answer_id, source_id, since, until)
        direction = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM feedback {where} ORDER BY created_at {direction}, id {direction}"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = [*params, limit, offset]
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params = [*params, offset]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return self._hydrate(rows)

    def count(
        self,
        *,
        rating: Rating | str | None = None,
        query: str | None = None,
        answer_id: str | None = None,
        source_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> int:
        """Number of records matching the filters (same semantics as ``search``)."""
        where, params = self._filters(rating, query, answer_id, source_id, since, until)
        with self._lock:
            row = self._conn.execute(f"SELECT COUNT(*) AS n FROM feedback {where}", params).fetchone()
        return int(row["n"])

    def delete(self, feedback_id: int) -> bool:
        """Delete one record and its sources. Returns False if it did not exist."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
        return cursor.rowcount > 0

    def delete_before(self, timestamp: float) -> int:
        """Delete every record created strictly before ``timestamp``. Returns the count removed."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM feedback WHERE created_at < ?", (timestamp,))
        return cursor.rowcount

    def _filters(
        self,
        rating: Rating | str | None,
        query: str | None,
        answer_id: str | None,
        source_id: str | None,
        since: float | None,
        until: float | None,
    ) -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if rating is not None:
            clauses.append("rating = ?")
            params.append(coerce_rating(rating).value)
        if query is not None:
            clauses.append("query_norm = ?")
            params.append(normalize_query(query))
        if answer_id is not None:
            clauses.append("answer_id = ?")
            params.append(answer_id.strip())
        if source_id is not None:
            clauses.append("id IN (SELECT feedback_id FROM feedback_sources WHERE source_id = ?)")
            params.append(source_id.strip())
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at < ?")
            params.append(float(until))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params

    def _hydrate(self, rows: Sequence[Mapping[str, object] | sqlite3.Row]) -> list[FeedbackRecord]:
        ids = [int(row["id"]) for row in rows]
        sources = self._sources_for(ids)
        return [
            FeedbackRecord(
                id=int(row["id"]),
                query=str(row["query"]),
                query_norm=str(row["query_norm"]),
                answer_id=str(row["answer_id"]),
                rating=Rating(str(row["rating"])),
                source_ids=sources.get(int(row["id"]), ()),
                comment=row["comment"],
                created_at=float(row["created_at"]),
            )
            for row in rows
        ]

    def _sources_for(self, feedback_ids: Sequence[int]) -> dict[int, tuple[str, ...]]:
        collected: dict[int, list[str]] = {}
        for start in range(0, len(feedback_ids), SQL_CHUNK):
            chunk = feedback_ids[start:start + SQL_CHUNK]
            marks = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT feedback_id, source_id FROM feedback_sources "
                f"WHERE feedback_id IN ({marks}) ORDER BY feedback_id, position",
                list(chunk),
            ).fetchall()
            for row in rows:
                collected.setdefault(int(row["feedback_id"]), []).append(str(row["source_id"]))
        return {feedback_id: tuple(values) for feedback_id, values in collected.items()}
