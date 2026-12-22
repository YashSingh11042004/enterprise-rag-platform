"""Near-duplicate chunk removal using word n-gram shingles and Jaccard similarity.

Two chunks are compared by the sets of word n-grams ("shingles") they contain. The Jaccard
similarity of those sets is ``|A & B| / |A | B|``. Chunks whose similarity to an already
kept chunk reaches the threshold are removed.

Behaviour at the edges:

* A chunk with no word tokens is never treated as a duplicate and is always kept.
* A text shorter than ``n`` words yields a single shingle made of all its words, so two
  short texts are duplicates only when they are identical.
* The comparison is greedy and order dependent: the first occurrence of a passage is the
  one kept, which matches the ranking order of retrieval results.

The cost is quadratic in the number of chunks, which is acceptable for the candidate sets
produced by a single retrieval call. Shingle sets are computed once per chunk.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from context.similarity import words

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.8
DEFAULT_NGRAM = 3


@dataclass(frozen=True)
class DuplicateRecord:
    """A chunk that was removed, with the kept chunk it duplicated."""

    removed_id: str
    kept_id: str
    similarity: float


@dataclass(frozen=True)
class DedupeResult:
    """Kept chunks in input order, plus one record per removed chunk."""

    kept: list[Mapping[str, Any]] = field(default_factory=list)
    duplicates: list[DuplicateRecord] = field(default_factory=list)

    @property
    def removed_count(self) -> int:
        """Number of chunks removed as near-duplicates."""
        return len(self.duplicates)


def shingles(text: str, n: int = DEFAULT_NGRAM) -> frozenset[tuple[str, ...]]:
    """Word n-grams of ``text``. Returns an empty set when the text has no words."""
    if n < 1:
        raise ValueError("n must be at least 1")
    tokens = words(text)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a: AbstractSet[Any], b: AbstractSet[Any]) -> float:
    """Jaccard similarity of two sets. Two empty sets are identical (1.0); one empty set gives 0.0."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    intersection = len(a & b) if len(a) <= len(b) else len(b & a)
    union = len(a) + len(b) - intersection
    return intersection / union


def _chunk_id(chunk: Mapping[str, Any], index: int, id_key: str) -> str:
    value = chunk.get(id_key)
    return str(value) if value is not None else f"#{index}"


def dedupe_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    ngram: int = DEFAULT_NGRAM,
    text_key: str = "text",
    id_key: str = "id",
) -> DedupeResult:
    """Remove chunks whose shingle Jaccard similarity to a kept chunk is at least ``threshold``.

    Each removed chunk is reported with the id of the kept chunk it matched and the
    similarity that triggered removal. ``threshold`` must be in ``(0, 1]``; a value of 1.0
    removes only chunks with identical shingle sets.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    kept: list[Mapping[str, Any]] = []
    kept_ids: list[str] = []
    kept_shingles: list[frozenset[tuple[str, ...]]] = []
    duplicates: list[DuplicateRecord] = []

    for index, chunk in enumerate(chunks):
        chunk_id = _chunk_id(chunk, index, id_key)
        grams = shingles(str(chunk.get(text_key, "")), ngram)
        if not grams:
            kept.append(chunk)
            kept_ids.append(chunk_id)
            kept_shingles.append(grams)
            continue

        best_similarity = 0.0
        best_index = -1
        for position, other_grams in enumerate(kept_shingles):
            similarity = jaccard(grams, other_grams)
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = position

        if best_index >= 0 and best_similarity >= threshold:
            duplicates.append(
                DuplicateRecord(
                    removed_id=chunk_id,
                    kept_id=kept_ids[best_index],
                    similarity=round(best_similarity, 4),
                )
            )
            continue

        kept.append(chunk)
        kept_ids.append(chunk_id)
        kept_shingles.append(grams)

    logger.debug("dedupe kept %d chunks, removed %d", len(kept), len(duplicates))
    return DedupeResult(kept=kept, duplicates=duplicates)
