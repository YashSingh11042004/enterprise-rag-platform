"""Numeric consistency checks: every quantity in a claim should appear in its source.

Lexical overlap treats "30 days" and "14 days" as mostly similar because the unit word matches.
This module compares quantities as values instead:

* digits with thousands separators, decimals and scale words ("1,500,000", "$1.5 million"),
* percentages ("20%", "20 percent"),
* word numbers followed by a unit ("two weeks"),
* units are normalised ("days" and "day" are the same, "$" and "USD" are both currency).

A mention matches a source mention when the values are equal and the units agree. A missing
unit on either side is treated as compatible, because sources often write "1,500,000 dollars"
where a claim writes "$1.5 million". Years are ordinary numbers, so "2019" must appear in the
source as well.

Known limits: fractions written as words ("a half") and currencies other than those listed
are not recognised, so they are ignored rather than flagged.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_SCALES: dict[str, float] = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}
_UNIT_ALIASES: dict[str, str] = {
    "%": "percent",
    "percent": "percent",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "hour": "hour",
    "hours": "hour",
    "minute": "minute",
    "minutes": "minute",
    "kg": "kg",
    "km": "km",
    "usd": "currency",
    "eur": "currency",
    "gbp": "currency",
}
_CURRENCY_SYMBOLS = frozenset("$\u20ac\u00a3")
_WORD_VALUES: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "hundred": 100,
}

_DIGIT_RE = re.compile(
    r"(?<![\w.])(?P<currency>[$\u20ac\u00a3])?\s?"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion)\b)?"
    r"(?:\s*(?P<unit>%|percent\b|days?\b|weeks?\b|months?\b|years?\b|hours?\b|minutes?\b"
    r"|kg\b|km\b|usd\b|eur\b|gbp\b))?",
    re.IGNORECASE,
)
_WORD_RE = re.compile(
    r"\b(?P<word>" + "|".join(sorted(_WORD_VALUES, key=len, reverse=True)) + r")\s+"
    r"(?P<unit>days?|weeks?|months?|years?|hours?|minutes?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericMention:
    """A quantity found in text. ``unit`` is canonical (for example ``"day"``) or ``None``."""

    value: float
    unit: str | None
    raw: str


@dataclass(frozen=True)
class NumericCheck:
    """Outcome of :func:`check_numbers` for one claim."""

    claimed: tuple[NumericMention, ...]
    unmatched: tuple[NumericMention, ...]

    @property
    def all_matched(self) -> bool:
        """True when every quantity in the claim has a counterpart in the source."""
        return not self.unmatched


def _canonical_unit(raw_unit: str | None, currency: str | None) -> str | None:
    if currency and currency in _CURRENCY_SYMBOLS:
        return "currency"
    if raw_unit is None:
        return None
    return _UNIT_ALIASES.get(raw_unit.lower())


def extract_numbers(text: str) -> list[NumericMention]:
    """Every quantity in ``text``, in order of appearance."""
    found: list[tuple[int, NumericMention]] = []
    for match in _DIGIT_RE.finditer(text):
        number = float(match.group("number").replace(",", ""))
        scale = match.group("scale")
        if scale:
            number *= _SCALES[scale.lower()]
        unit = _canonical_unit(match.group("unit"), match.group("currency"))
        found.append((match.start(), NumericMention(value=number, unit=unit, raw=match.group(0).strip())))

    for match in _WORD_RE.finditer(text):
        value = float(_WORD_VALUES[match.group("word").lower()])
        unit = _canonical_unit(match.group("unit"), None)
        found.append((match.start(), NumericMention(value=value, unit=unit, raw=match.group(0))))

    found.sort(key=lambda item: item[0])
    return [mention for _, mention in found]


def _matches(mention: NumericMention, candidates: Sequence[NumericMention]) -> bool:
    for candidate in candidates:
        if abs(candidate.value - mention.value) > 1e-9:
            continue
        if mention.unit is None or candidate.unit is None or mention.unit == candidate.unit:
            return True
    return False


def check_numbers(claim: str, source: str) -> NumericCheck:
    """Compare the quantities in ``claim`` with those in ``source``.

    A claim with no quantities trivially passes, so this check only penalises claims that
    make a numeric statement the source does not back up.
    """
    claimed = tuple(extract_numbers(claim))
    available = extract_numbers(source)
    unmatched = tuple(mention for mention in claimed if not _matches(mention, available))
    return NumericCheck(claimed=claimed, unmatched=unmatched)
