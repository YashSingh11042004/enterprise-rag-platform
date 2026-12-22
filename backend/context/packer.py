"""Pack ranked chunks into a context string under a token budget.

Selection uses maximal marginal relevance (MMR). Each round picks the candidate that
maximises::

    lambda * relevance - (1 - lambda) * max_similarity_to_selected

where relevance is the chunk score min-max normalised over the candidates and similarity is
cosine similarity of stemmed term vectors. With ``mmr=False`` the chunks are taken in
relevance order instead.

Every candidate that does not make it into the context is reported in ``dropped`` with one
of these reasons:

``empty_text``
    the chunk has no text.
``below_min_score``
    its score is under ``min_score``.
``redundant``
    it is at least ``redundancy_threshold`` similar to a chunk already selected.
``over_budget``
    it does not fit in the tokens still available.
``max_chunks``
    the chunk limit was reached first.

Block costs include the separator and the widest possible source number, so the reported
``tokens_used`` never exceeds ``token_budget``. Source numbers in the context are 1-based
and follow the order of the chunks in the context, which is the order
:class:`context.citations.CitationIndex` assigns.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from context.similarity import cosine_similarity, term_counts
from context.tokens import estimate_tokens

logger = logging.getLogger(__name__)

DEFAULT_SEPARATOR = "\n\n---\n\n"
REASON_EMPTY = "empty_text"
REASON_MIN_SCORE = "below_min_score"
REASON_REDUNDANT = "redundant"
REASON_OVER_BUDGET = "over_budget"
REASON_MAX_CHUNKS = "max_chunks"
DROP_REASONS: tuple[str, ...] = (
    REASON_EMPTY,
    REASON_MIN_SCORE,
    REASON_REDUNDANT,
    REASON_OVER_BUDGET,
    REASON_MAX_CHUNKS,
)

Estimator = Callable[[str], int]


@dataclass(frozen=True)
class DroppedChunk:
    """A chunk that was not packed, with the reason and a human readable detail."""

    chunk_id: str
    reason: str
    detail: str


@dataclass(frozen=True)
class PackedContext:
    """Result of :func:`pack_context`.

    ``chunk_ids`` and ``numbers`` describe the selected chunks in context order. ``numbers``
    maps each chunk id to the 1-based source number used in the context text.
    """

    text: str
    chunk_ids: tuple[str, ...]
    numbers: Mapping[str, int]
    dropped: tuple[DroppedChunk, ...]
    tokens_used: int
    token_budget: int

    @property
    def selected_count(self) -> int:
        """Number of chunks included in the context."""
        return len(self.chunk_ids)

    def dropped_by_reason(self) -> dict[str, int]:
        """Count of dropped chunks per reason, for logging and metrics."""
        counts: Counter[str] = Counter(item.reason for item in self.dropped)
        return dict(sorted(counts.items()))


@dataclass
class _Candidate:
    position: int
    chunk_id: str
    text: str
    source: str
    page: Any
    relevance: float
    vector: Counter[str]
    cost: int
    max_similarity: float = field(default=0.0)


def _chunk_id(chunk: Mapping[str, Any], position: int) -> str:
    value = chunk.get("id")
    return str(value) if value is not None else f"chunk-{position}"


def _raw_score(chunk: Mapping[str, Any], position: int) -> float:
    value = chunk.get("score")
    if value is None:
        return 1.0 / (position + 1)
    return float(value)


def render_block(number: int, source: str, page: Any, text: str) -> str:
    """Render one chunk as a numbered context block.

    The header format is ``[Source n: document, page p]``. The page part is omitted when
    the page is missing.
    """
    page_part = f", page {page}" if page not in (None, "") else ""
    origin = source or "unknown source"
    return f"[Source {number}: {origin}{page_part}]\n{text}"


def _normalise(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high - low <= 1e-12:
        return [1.0] * len(scores)
    return [(value - low) / (high - low) for value in scores]


def _selection_key(candidate: _Candidate, use_mmr: bool, mmr_lambda: float) -> tuple[float, float, int]:
    if use_mmr:
        value = mmr_lambda * candidate.relevance - (1.0 - mmr_lambda) * candidate.max_similarity
    else:
        value = candidate.relevance
    return (value, candidate.relevance, -candidate.position)


def _validate(token_budget: int, mmr_lambda: float, redundancy_threshold: float, max_chunks: int | None) -> None:
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if not 0.0 <= mmr_lambda <= 1.0:
        raise ValueError("mmr_lambda must be between 0 and 1")
    if not 0.0 < redundancy_threshold <= 1.0:
        raise ValueError("redundancy_threshold must be in (0, 1]")
    if max_chunks is not None and max_chunks < 1:
        raise ValueError("max_chunks must be at least 1 when given")


def pack_context(
    chunks: Sequence[Mapping[str, Any]],
    *,
    token_budget: int,
    mmr: bool = True,
    mmr_lambda: float = 0.7,
    redundancy_threshold: float = 0.92,
    min_score: float | None = None,
    max_chunks: int | None = None,
    estimator: Estimator | None = None,
    separator: str = DEFAULT_SEPARATOR,
) -> PackedContext:
    """Select and format chunks so the context fits within ``token_budget`` estimated tokens.

    ``chunks`` are ranked dictionaries with ``text`` and optionally ``id``, ``source``,
    ``page`` and ``score``. A missing score falls back to a rank-based score, so input order
    still matters. Duplicate ids raise ``ValueError``.
    """
    _validate(token_budget, mmr_lambda, redundancy_threshold, max_chunks)
    measure: Estimator = estimator if estimator is not None else (lambda value: estimate_tokens(value))

    dropped: list[tuple[int, DroppedChunk]] = []
    prepared: list[tuple[int, str, str, str, Any, float]] = []
    seen_ids: set[str] = set()
    for position, chunk in enumerate(chunks):
        chunk_id = _chunk_id(chunk, position)
        if chunk_id in seen_ids:
            raise ValueError(f"duplicate chunk id {chunk_id!r}")
        seen_ids.add(chunk_id)
        text = str(chunk.get("text", "")).strip()
        if not text:
            dropped.append((position, DroppedChunk(chunk_id, REASON_EMPTY, "chunk has no text")))
            continue
        score = _raw_score(chunk, position)
        if min_score is not None and score < min_score:
            dropped.append(
                (position, DroppedChunk(chunk_id, REASON_MIN_SCORE, f"score {score:.3f} < {min_score:.3f}"))
            )
            continue
        source = str(chunk.get("source") or "")
        prepared.append((position, chunk_id, text, source, chunk.get("page"), score))

    relevance = _normalise([item[5] for item in prepared])
    width_placeholder = max(len(prepared), 1)
    separator_cost = measure(separator)
    pool: list[_Candidate] = []
    for (position, chunk_id, text, source, page, _), rel in zip(prepared, relevance):
        block_cost = measure(render_block(width_placeholder, source, page, text))
        pool.append(
            _Candidate(
                position=position,
                chunk_id=chunk_id,
                text=text,
                source=source,
                page=page,
                relevance=rel,
                vector=term_counts(text),
                cost=block_cost + separator_cost,
            )
        )

    selected: list[_Candidate] = []
    used = 0
    while pool:
        if max_chunks is not None and len(selected) >= max_chunks:
            for candidate in pool:
                dropped.append(
                    (
                        candidate.position,
                        DroppedChunk(candidate.chunk_id, REASON_MAX_CHUNKS, f"limit of {max_chunks} chunks reached"),
                    )
                )
            break

        remaining_budget = token_budget - used
        eligible: list[_Candidate] = []
        for candidate in pool:
            if candidate.cost > remaining_budget:
                dropped.append(
                    (
                        candidate.position,
                        DroppedChunk(
                            candidate.chunk_id,
                            REASON_OVER_BUDGET,
                            f"needs {candidate.cost} tokens, {max(remaining_budget, 0)} left",
                        ),
                    )
                )
                continue
            similarity = max(
                (cosine_similarity(candidate.vector, chosen.vector) for chosen in selected),
                default=0.0,
            )
            if similarity >= redundancy_threshold:
                dropped.append(
                    (
                        candidate.position,
                        DroppedChunk(
                            candidate.chunk_id,
                            REASON_REDUNDANT,
                            f"similarity {similarity:.2f} to a selected chunk",
                        ),
                    )
                )
                continue
            candidate.max_similarity = similarity
            eligible.append(candidate)

        pool = eligible
        if not pool:
            break
        chosen = max(pool, key=lambda item: _selection_key(item, mmr, mmr_lambda))
        selected.append(chosen)
        used += chosen.cost
        pool = [item for item in pool if item is not chosen]

    selected.sort(key=lambda item: item.position)
    blocks = [
        render_block(number, candidate.source, candidate.page, candidate.text)
        for number, candidate in enumerate(selected, start=1)
    ]
    tokens_used = 0
    if blocks:
        tokens_used = sum(measure(block) for block in blocks) + separator_cost * (len(blocks) - 1)
    if tokens_used > token_budget:
        raise RuntimeError(
            f"internal budget accounting error: {tokens_used} tokens used of {token_budget}"
        )

    dropped.sort(key=lambda item: item[0])
    result = PackedContext(
        text=separator.join(blocks),
        chunk_ids=tuple(candidate.chunk_id for candidate in selected),
        numbers={candidate.chunk_id: number for number, candidate in enumerate(selected, start=1)},
        dropped=tuple(record for _, record in dropped),
        tokens_used=tokens_used,
        token_budget=token_budget,
    )
    logger.debug(
        "packed %d of %d chunks into %d/%d tokens, drops=%s",
        result.selected_count,
        len(chunks),
        tokens_used,
        token_budget,
        result.dropped_by_reason(),
    )
    return result
