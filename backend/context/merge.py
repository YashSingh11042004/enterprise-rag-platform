"""Merge neighbouring chunks of the same document into contiguous passages.

Chunking splits a document at fixed sizes, so an answer that spans a chunk boundary is
retrieved as two fragments. Merging adjacent fragments restores the passage and saves
budget, because shared text is emitted only once.

Chunks are compared in document order, not in ranking order, so relevance ranking does not
prevent a merge. Two chunks are adjacent when they have the same ``source`` and their
position is close:

* when both have a numeric ``page``, the page difference must be between 0 and ``max_gap``,
* otherwise, when both have a numeric ``order_key`` (for example a chunk ordinal), the
  difference must be between 1 and ``max_gap``,
* chunks without a numeric position are never merged.

When the end of one text repeats the start of the next (chunk overlap), the repeated words
are removed once, up to :data:`MAX_OVERLAP_WORDS` words.

Output groups are ordered by the first appearance of any member in the input, so the
relevance ranking of the input is preserved.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MAX_OVERLAP_WORDS = 30
Position = tuple[str, float]


@dataclass(frozen=True)
class _Member:
    input_index: int
    member_id: Any
    source: Any
    page: Any
    position: Position
    text: str
    score: float


def _position(chunk: Mapping[str, Any], page_key: str, order_key: str) -> Position | None:
    """``("page", n)`` or ``("order", n)`` for the chunk, preferring the page; ``None`` if neither is numeric."""
    for kind, key in (("page", page_key), ("order", order_key)):
        value = chunk.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (kind, float(value))
    return None


def _adjacent(previous: _Member, current: _Member, max_gap: int) -> bool:
    if previous.source != current.source or previous.position[0] != current.position[0]:
        return False
    gap = current.position[1] - previous.position[1]
    minimum = 0.0 if current.position[0] == "page" else 1.0
    return minimum <= gap <= max_gap


def remove_overlap(previous: str, following: str) -> str:
    """``following`` with the longest word-level prefix that repeats the end of ``previous`` removed.

    Returns ``following`` unchanged when the two texts share no overlap.
    """
    prev_words = previous.split()
    next_words = following.split()
    limit = min(len(prev_words), len(next_words), MAX_OVERLAP_WORDS)
    for size in range(limit, 0, -1):
        if prev_words[-size:] == next_words[:size]:
            return " ".join(next_words[size:])
    return following


def _join(texts: Sequence[str], separator: str) -> str:
    result = ""
    for text in texts:
        if not result:
            result = text
            continue
        trimmed = remove_overlap(result, text)
        if trimmed == text:
            result = f"{result}{separator}{text}"
        elif trimmed:
            result = f"{result} {trimmed}"
    return result


def merge_adjacent_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    max_gap: int = 1,
    separator: str = "\n",
    id_key: str = "id",
    source_key: str = "source",
    page_key: str = "page",
    order_key: str = "chunk_index",
    text_key: str = "text",
    score_key: str = "score",
) -> list[dict[str, Any]]:
    """Merge adjacent chunks and return dictionaries shaped like the input.

    A merged chunk takes its id from the first member in input order, its source and page
    from the first member in document order, its score from the highest member score, and
    has a ``merged_ids`` tuple listing every member id in document order. Raises
    ``ValueError`` for a negative ``max_gap``.
    """
    if max_gap < 0:
        raise ValueError("max_gap must not be negative")

    members: list[_Member] = []
    unpositioned: list[_Member] = []
    for index, chunk in enumerate(chunks):
        member = _Member(
            input_index=index,
            member_id=chunk.get(id_key, f"#{index}"),
            source=chunk.get(source_key),
            page=chunk.get(page_key),
            position=_position(chunk, page_key, order_key) or ("none", 0.0),
            text=str(chunk.get(text_key, "")).strip(),
            score=float(chunk.get(score_key, 0.0) or 0.0),
        )
        if member.position[0] == "none":
            unpositioned.append(member)
        else:
            members.append(member)

    members.sort(key=lambda m: (str(m.source), m.position[0], m.position[1], m.input_index))
    runs: list[list[_Member]] = []
    for member in members:
        if runs and _adjacent(runs[-1][-1], member, max_gap):
            runs[-1].append(member)
        else:
            runs.append([member])
    runs.extend([member] for member in unpositioned)
    runs.sort(key=lambda run: min(m.input_index for m in run))

    merged: list[dict[str, Any]] = []
    for run in runs:
        in_input_order = sorted(run, key=lambda m: m.input_index)
        first_in_document = run[0]
        merged.append(
            {
                "id": in_input_order[0].member_id,
                "source": first_in_document.source,
                "page": first_in_document.page,
                text_key: _join([m.text for m in run], separator),
                score_key: round(max(m.score for m in run), 4),
                "merged_ids": tuple(m.member_id for m in run),
            }
        )
    logger.debug("merged %d chunks into %d passages", len(chunks), len(merged))
    return merged
