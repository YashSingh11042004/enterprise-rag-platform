"""Metadata hints from the opening lines of a document, plus a page count.

Everything here is a heuristic over plain text. Each field is documented with
the rule that produced it, and ``DocumentMetadata.evidence`` keeps the matched
snippet for every field that was found, so a caller can audit a guess.

Title
    1. A line of the form ``Title: ...`` (case-insensitive) in the head wins.
    2. Otherwise the first head line that looks like a heading: 4 to 120
       characters, at least three letters, not a date, version or label line,
       and not ending in a sentence terminator (``.``, ``?``, ``!``).

Date
    A ``Date:`` / ``Dated:`` / ``Published:`` label is parsed first. Otherwise
    the earliest valid date in the head is used. Accepted forms are ISO
    ``2024-03-15``, ``15 March 2024``, ``March 15, 2024`` (English month names)
    and numeric ``dd/mm/yyyy`` or ``mm/dd/yyyy``. A numeric date whose two
    leading parts are both 12 or less is ambiguous and is ignored. Years must
    fall between 1900 and 2100. Dates are returned as ISO ``YYYY-MM-DD``.

Version
    The first ``Version X``, ``Ver X``, ``Rev X``, ``Revision X``, ``Edition X``
    or bare ``vN.N`` token in the head. Version strings keep their dotted form,
    for example ``2.1``.

Page count
    Pages are separated by form feed characters (``\\f``), which is how text
    extractors usually mark page breaks. A trailing separator does not add an
    empty page. Whitespace-only text has zero pages.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

logger = logging.getLogger(__name__)

DEFAULT_HEAD_LINES = 30
MIN_YEAR = 1900
MAX_YEAR = 2100
TITLE_MIN_CHARS = 4
TITLE_MAX_CHARS = 120

_MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))

_TITLE_LABEL_RE = re.compile(r"^\s*title\s*[:\-]\s*(?P<value>\S.*?)\s*$", re.IGNORECASE)
_DATE_LABEL_RE = re.compile(
    r"^\s*(?:date|dated|published|issued)\s*[:\-]\s*(?P<value>\S.*?)\s*$", re.IGNORECASE
)
_ISO_DATE_RE = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b")
_NUMERIC_DATE_RE = re.compile(r"\b(?P<a>\d{1,2})[/.](?P<b>\d{1,2})[/.](?P<y>\d{4})\b")
_DAY_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MONTH_PATTERN})\.?,?\s+(?P<y>\d{{4}})\b",
    re.IGNORECASE,
)
_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_PATTERN})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b",
    re.IGNORECASE,
)
_VERSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:version|ver)\b\.?\s*[:#]?\s*v?(?P<v>\d+(?:\.\d+){0,3}[a-z]?)\b", re.IGNORECASE),
    re.compile(r"\b(?:rev|revision)\b\.?\s*[:#]?\s*(?P<v>\d+(?:\.\d+)*|[A-Z])\b", re.IGNORECASE),
    re.compile(r"\bedition\b\s*[:#]?\s*(?P<v>\d+[a-z]?)\b", re.IGNORECASE),
    re.compile(r"\bv(?P<v>\d+(?:\.\d+){1,3})\b", re.IGNORECASE),
)
_NOT_TITLE_RE = re.compile(
    r"^(?:date|dated|published|issued|version|ver|rev|revision|edition|page|author|"
    r"subject|ref|reference)\b",
    re.IGNORECASE,
)


@dataclass
class DocumentMetadata:
    """Metadata hints extracted from a document.

    ``evidence`` maps each found field (``title``, ``date``, ``version``) to the
    text snippet that produced it. Fields that were not found are None.
    """

    title: str | None = None
    date: str | None = None
    version: str | None = None
    page_count: int = 0
    evidence: dict[str, str] = field(default_factory=dict)

    def found_fields(self) -> list[str]:
        """Names of the title, date and version fields that were found."""
        return [name for name in ("title", "date", "version") if getattr(self, name) is not None]


def count_pages(text: str) -> int:
    """Number of pages, counted from form feed separators.

    ``"a\\fb"`` has two pages, ``"a\\fb\\f"`` also has two because the trailing
    separator does not start a new page, and text that is empty or whitespace
    has none.
    """
    if not text.strip():
        return 0
    parts = text.split("\f")
    if len(parts) > 1 and parts[-1] == "":
        parts.pop()
    return len(parts)


def _head_lines(text: str, head_lines: int) -> list[str]:
    lines = text.replace("\f", "\n").splitlines()
    return [line for line in lines if line.strip()][:head_lines]


def _valid_iso(year: int, month: int, day: int) -> str | None:
    if not MIN_YEAR <= year <= MAX_YEAR:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_date_fragment(fragment: str) -> str | None:
    """Parse one date written in a supported form and return ``YYYY-MM-DD``, or None."""
    candidates = _date_candidates(fragment)
    return candidates[0][1] if candidates else None


def _date_candidates(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for match in _ISO_DATE_RE.finditer(text):
        iso = _valid_iso(int(match["y"]), int(match["m"]), int(match["d"]))
        if iso:
            found.append((match.start(), iso))
    for match in _NUMERIC_DATE_RE.finditer(text):
        first, second = int(match["a"]), int(match["b"])
        year = int(match["y"])
        if first > 12 and second <= 12:
            iso = _valid_iso(year, second, first)
        elif second > 12 and first <= 12:
            iso = _valid_iso(year, first, second)
        elif first == second:
            iso = _valid_iso(year, first, second)
        else:
            iso = None  # both parts <= 12 and different: day-first or month-first is unknowable
        if iso:
            found.append((match.start(), iso))
    for match in _DAY_MONTH_YEAR_RE.finditer(text):
        iso = _valid_iso(int(match["y"]), _MONTHS[match["mon"].lower()], int(match["d"]))
        if iso:
            found.append((match.start(), iso))
    for match in _MONTH_DAY_YEAR_RE.finditer(text):
        iso = _valid_iso(int(match["y"]), _MONTHS[match["mon"].lower()], int(match["d"]))
        if iso:
            found.append((match.start(), iso))
    found.sort(key=lambda item: item[0])
    return found


def extract_date(lines: Iterable[str]) -> tuple[str, str] | None:
    """Return ``(iso_date, snippet)`` for the first usable date in ``lines``.

    A labelled ``Date:`` line is preferred. Otherwise the earliest valid date
    anywhere in the lines is used.
    """
    materialised = list(lines)
    for line in materialised:
        label = _DATE_LABEL_RE.match(line)
        if label:
            iso = parse_date_fragment(label["value"])
            if iso:
                return iso, label["value"]
    for line in materialised:
        candidates = _date_candidates(line)
        if candidates:
            _, iso = candidates[0]
            return iso, line.strip()
    return None


def _looks_like_title(line: str) -> bool:
    stripped = line.strip()
    if not TITLE_MIN_CHARS <= len(stripped) <= TITLE_MAX_CHARS:
        return False
    if sum(ch.isalpha() for ch in stripped) < 3:
        return False
    if stripped.endswith((".", "?", "!")):
        return False
    if _NOT_TITLE_RE.match(stripped):
        return False
    return not _date_candidates(stripped)


def extract_title(lines: Iterable[str]) -> tuple[str, str] | None:
    """Return ``(title, source)`` where source is ``label`` or ``heading``, or None."""
    materialised = list(lines)
    for line in materialised:
        label = _TITLE_LABEL_RE.match(line)
        if label:
            return label["value"], "label"
    for line in materialised:
        if _looks_like_title(line):
            return line.strip(), "heading"
    return None


def extract_version(lines: Iterable[str]) -> tuple[str, str] | None:
    """Return ``(version, snippet)`` for the first version hint in ``lines``.

    Lines are scanned top to bottom. Within a line the patterns are tried in
    the order version, revision, edition, bare ``vN.N``.
    """
    for line in lines:
        for pattern in _VERSION_PATTERNS:
            match = pattern.search(line)
            if match is not None:
                return match["v"], match.group(0).strip()
    return None


def extract_metadata(text: str, head_lines: int = DEFAULT_HEAD_LINES) -> DocumentMetadata:
    """Extract title, date, version and page count from the first ``head_lines`` non-blank lines.

    Raises ``ValueError`` if ``head_lines`` is less than 1.
    """
    if head_lines < 1:
        raise ValueError(f"head_lines must be at least 1, got {head_lines}")
    head = _head_lines(text, head_lines)
    metadata = DocumentMetadata(page_count=count_pages(text))
    title = extract_title(head)
    if title is not None:
        metadata.title = title[0]
        metadata.evidence["title"] = title[1]
    found_date = extract_date(head)
    if found_date is not None:
        metadata.date = found_date[0]
        metadata.evidence["date"] = found_date[1]
    found_version = extract_version(head)
    if found_version is not None:
        metadata.version = found_version[0]
        metadata.evidence["version"] = found_version[1]
    logger.debug("metadata fields found: %s", metadata.found_fields())
    return metadata
