"""Citation index, marker rendering and marker parsing for cited answers.

A citation marker is a bracketed number such as ``[2]``, a list such as ``[1, 3]``, a range
such as ``[2-4]``, or a run of markers such as ``[1][2]``. The parser:

* ignores bracketed text that follows an identifier or a closing bracket with no space in
  between, so code like ``rows[0]`` is not mistaken for a citation;
* expands ranges and lists into individual numbers;
* records syntactic problems per marker instead of raising, so a caller can report them.

Recorded issues are ``zero_index`` (``[0]`` can never refer to a source because numbering
starts at 1), ``descending_range`` (``[4-2]``), ``range_too_large`` (more than
:data:`MAX_RANGE_SPAN` numbers in one range) and ``malformed_range`` (``[1-2-3]``).
Checking numbers against the number of available sources is left to the grounding layer.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MAX_RANGE_SPAN = 20
ISSUE_ZERO = "zero_index"
ISSUE_DESCENDING = "descending_range"
ISSUE_TOO_LARGE = "range_too_large"
ISSUE_MALFORMED = "malformed_range"

_MARKER_RE = re.compile(r"(?<!\w)\[\s*(\d+(?:\s*(?:-|\u2013|,)\s*\d+)*)\s*\]")
_PIECE_RE = re.compile(r"(\d+)(?:\s*[-\u2013]\s*(\d+))?")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")
_REPEATED_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class CitationMarker:
    """One bracketed citation found in answer text.

    ``numbers`` holds the positive numbers the marker refers to, expanded and de-duplicated
    in order of appearance. ``issues`` lists syntactic problems. A marker with issues may
    still contribute its valid numbers.
    """

    start: int
    end: int
    raw: str
    numbers: tuple[int, ...]
    issues: tuple[str, ...] = ()

    @property
    def is_well_formed(self) -> bool:
        """True when the marker has no syntactic issues."""
        return not self.issues


@dataclass(frozen=True)
class SourceRef:
    """A numbered source: the chunk it came from, its document and its page."""

    number: int
    chunk_id: str
    source: str
    page: Any = None


def _parse_inner(inner: str) -> tuple[list[int], list[str]]:
    numbers: list[int] = []
    issues: list[str] = []
    for piece in re.split(r"\s*,\s*", inner.strip()):
        match = _PIECE_RE.fullmatch(piece.strip())
        if match is None:
            issues.append(ISSUE_MALFORMED)
            continue
        low = int(match.group(1))
        high = int(match.group(2)) if match.group(2) is not None else low
        if match.group(2) is None:
            if low == 0:
                issues.append(ISSUE_ZERO)
            else:
                numbers.append(low)
            continue
        if high < low:
            issues.append(ISSUE_DESCENDING)
            continue
        if high - low + 1 > MAX_RANGE_SPAN:
            issues.append(ISSUE_TOO_LARGE)
            continue
        if low == 0:
            issues.append(ISSUE_ZERO)
        numbers.extend(n for n in range(max(low, 1), high + 1))
    return numbers, issues


def parse_citation_markers(text: str) -> list[CitationMarker]:
    """Every citation marker in ``text``, in order of appearance."""
    markers: list[CitationMarker] = []
    for match in _MARKER_RE.finditer(text):
        numbers, issues = _parse_inner(match.group(1))
        unique: list[int] = []
        for number in numbers:
            if number not in unique:
                unique.append(number)
        markers.append(
            CitationMarker(
                start=match.start(),
                end=match.end(),
                raw=match.group(0),
                numbers=tuple(unique),
                issues=tuple(dict.fromkeys(issues)),
            )
        )
    return markers


def cited_numbers(text: str) -> tuple[int, ...]:
    """Sorted, unique positive numbers cited anywhere in ``text``, ignoring malformed markers."""
    found: set[int] = set()
    for marker in parse_citation_markers(text):
        if marker.is_well_formed:
            found.update(marker.numbers)
    return tuple(sorted(found))


def strip_citation_markers(text: str) -> str:
    """``text`` with every citation marker removed and the spacing around it tidied."""
    without = _MARKER_RE.sub("", text)
    without = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", without)
    return _REPEATED_SPACE_RE.sub(" ", without).strip()


def format_markers(numbers: Iterable[int]) -> str:
    """Render numbers as adjacent markers, for example ``[1][3]``. Duplicates are merged."""
    unique = sorted(set(numbers))
    if any(number < 1 for number in unique):
        raise ValueError("citation numbers start at 1")
    return "".join(f"[{number}]" for number in unique)


class CitationIndex:
    """Maps chunk ids to 1-based source numbers and back.

    Build it from the same ordered chunks that were packed into the context, so that the
    ``[n]`` markers the model writes refer to the numbered blocks it was shown.
    """

    def __init__(self, refs: Sequence[SourceRef]) -> None:
        self._by_number: dict[int, SourceRef] = {}
        self._by_chunk: dict[str, SourceRef] = {}
        for ref in refs:
            if ref.number < 1:
                raise ValueError("source numbers start at 1")
            if ref.number in self._by_number:
                raise ValueError(f"duplicate source number {ref.number}")
            if ref.chunk_id in self._by_chunk:
                raise ValueError(f"duplicate chunk id {ref.chunk_id!r}")
            self._by_number[ref.number] = ref
            self._by_chunk[ref.chunk_id] = ref

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[Mapping[str, Any]],
        *,
        id_key: str = "id",
        source_key: str = "source",
        page_key: str = "page",
    ) -> CitationIndex:
        """Number ``chunks`` 1..n in the order given. Missing ids become ``chunk-<position>``."""
        refs: list[SourceRef] = []
        for position, chunk in enumerate(chunks):
            raw_id = chunk.get(id_key)
            chunk_id = str(raw_id) if raw_id is not None else f"chunk-{position}"
            refs.append(
                SourceRef(
                    number=position + 1,
                    chunk_id=chunk_id,
                    source=str(chunk.get(source_key) or "unknown source"),
                    page=chunk.get(page_key),
                )
            )
        return cls(refs)

    def __len__(self) -> int:
        return len(self._by_number)

    def __iter__(self) -> Iterator[SourceRef]:
        return iter(self._by_number[number] for number in sorted(self._by_number))

    def __contains__(self, chunk_id: object) -> bool:
        return chunk_id in self._by_chunk

    def number_for(self, chunk_id: str) -> int:
        """Source number of ``chunk_id``. Raises ``KeyError`` for an unknown id."""
        return self._by_chunk[chunk_id].number

    def marker(self, chunk_id: str) -> str:
        """The ``[n]`` marker for ``chunk_id``."""
        return f"[{self.number_for(chunk_id)}]"

    def get(self, number: int) -> SourceRef | None:
        """The source with this number, or ``None`` if no such source exists."""
        return self._by_number.get(number)

    def resolve(self, text: str) -> list[SourceRef]:
        """Sources cited in ``text`` that exist in this index, in citation order."""
        resolved: list[SourceRef] = []
        for marker in parse_citation_markers(text):
            for number in marker.numbers:
                ref = self._by_number.get(number)
                if ref is not None and ref not in resolved:
                    resolved.append(ref)
        return resolved

    def render_source_list(self) -> str:
        """A numbered list, one line per source, such as ``[1] report.pdf, page 3``."""
        lines = []
        for ref in self:
            page_part = f", page {ref.page}" if ref.page not in (None, "") else ""
            lines.append(f"[{ref.number}] {ref.source}{page_part}")
        return "\n".join(lines)


def with_source_list(answer: str, index: CitationIndex, heading: str = "Sources") -> str:
    """Append the rendered source list to ``answer``. Returns ``answer`` unchanged when there are no sources."""
    if len(index) == 0:
        return answer
    return f"{answer.rstrip()}\n\n{heading}:\n{index.render_source_list()}"
