"""Bounded edit distance and a frequency-ranked vocabulary index for typo correction.

The distance is implemented from scratch. Two refinements over the textbook
Levenshtein algorithm are used:

* a length check and a row-minimum cutoff stop the computation as soon as the
  distance is known to exceed the caller's bound, and
* an optional transposition operation (optimal string alignment) so that a swap of two
  adjacent letters such as "teh" -> "the" costs one edit instead of two.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

MIN_CORRECTABLE_LENGTH = 4


def max_distance_for(word: str) -> int:
    """Largest edit distance tolerated when correcting ``word``.

    Very short words are never corrected because almost every short word is one edit
    away from some other short word. Words of 4 to 7 characters allow a single edit and
    longer words allow two.
    """
    length = len(word)
    if length < MIN_CORRECTABLE_LENGTH:
        return 0
    if length < 8:
        return 1
    return 2


def edit_distance(
    a: str,
    b: str,
    max_distance: int | None = None,
    transpositions: bool = False,
) -> int:
    """Edit distance between ``a`` and ``b``.

    When ``max_distance`` is given the function returns ``max_distance + 1`` as soon as the
    true distance is known to be larger, so callers can test ``<= max_distance`` cheaply.
    With ``transpositions=True`` an adjacent swap counts as one edit (optimal string
    alignment distance).
    """
    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance must be non-negative")
    if a == b:
        return 0
    cap = None if max_distance is None else max_distance + 1
    if max_distance is not None and abs(len(a) - len(b)) > max_distance:
        return cap  # type: ignore[return-value]

    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    prev_min = 0
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            value = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (
                transpositions
                and i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
                and prev2 is not None
            ):
                value = min(value, prev2[j - 2] + 1)
            cur[j] = value
        cur_min = min(cur)
        # A transposition can reach two rows down, so both recent row minima must exceed the bound.
        if max_distance is not None and cur_min > max_distance and prev_min > max_distance:
            return cap  # type: ignore[return-value]
        prev2, prev, prev_min = prev, cur, cur_min

    result = prev[len(b)]
    if max_distance is not None and result > max_distance:
        return cap  # type: ignore[return-value]
    return result


def within_distance(a: str, b: str, max_distance: int, transpositions: bool = True) -> bool:
    """True when the edit distance between ``a`` and ``b`` is at most ``max_distance``."""
    return edit_distance(a, b, max_distance=max_distance, transpositions=transpositions) <= max_distance


class Vocabulary:
    """Case-insensitive word list with occurrence counts, indexed by word length.

    The length index lets ``candidates`` skip every word whose length alone already rules
    it out for the given bound, which keeps typo lookups fast on large vocabularies.
    """

    def __init__(self, words: Iterable[str] = ()) -> None:
        self._counts: dict[str, int] = {}
        self._by_length: dict[int, list[str]] = defaultdict(list)
        for word in words:
            self.add(word)

    def add(self, word: str, count: int = 1) -> None:
        """Add ``word`` (or increase its count). Blank words are ignored."""
        if count < 1:
            raise ValueError("count must be at least 1")
        normalized = word.strip().lower()
        if not normalized:
            return
        if normalized not in self._counts:
            self._by_length[len(normalized)].append(normalized)
            self._counts[normalized] = 0
        self._counts[normalized] += count

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and word.strip().lower() in self._counts

    def __len__(self) -> int:
        return len(self._counts)

    def frequency(self, word: str) -> int:
        """How many times ``word`` was added, or 0 if it is unknown."""
        return self._counts.get(word.strip().lower(), 0)

    def words(self) -> list[str]:
        """All distinct words in alphabetical order."""
        return sorted(self._counts)

    def candidates(self, word: str, max_distance: int | None = None) -> list[tuple[str, int]]:
        """Words within the distance bound of ``word``, best first.

        Results are sorted by distance, then by descending frequency, then alphabetically,
        so the ordering is fully deterministic. The word itself is never returned.
        """
        target = word.strip().lower()
        bound = max_distance_for(target) if max_distance is None else max_distance
        if bound <= 0 or not target:
            return []
        found: list[tuple[str, int]] = []
        low = max(1, len(target) - bound)
        for length in range(low, len(target) + bound + 1):
            for candidate in self._by_length.get(length, ()):
                if candidate == target:
                    continue
                distance = edit_distance(target, candidate, max_distance=bound, transpositions=True)
                if distance <= bound:
                    found.append((candidate, distance))
        found.sort(key=lambda item: (item[1], -self._counts[item[0]], item[0]))
        return found

    def best(self, word: str, max_distance: int | None = None) -> str | None:
        """The single most plausible correction for ``word``.

        Returns ``None`` when there is no candidate, or when the best candidates are tied on
        both distance and frequency. An ambiguous correction is worse than no correction.
        """
        found = self.candidates(word, max_distance)
        if not found:
            return None
        top_distance = found[0][1]
        tied = [name for name, distance in found if distance == top_distance]
        if len(tied) > 1 and self._counts[tied[0]] == self._counts[tied[1]]:
            return None
        return tied[0]
