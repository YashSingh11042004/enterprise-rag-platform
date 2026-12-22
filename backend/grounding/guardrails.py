"""Output guardrails: PII detection and redaction, refusal phrasing, length and fallback.

PII detection is pattern based and deliberately conservative about false positives:

* card numbers must pass the Luhn checksum,
* IBANs must pass the ISO 13616 mod-97 check,
* US social security numbers must not use the reserved area or group values,
* phone-like numbers need 10 to 15 digits (8 to 15 after a leading ``+``), which keeps
  dates such as ``2026-12-22`` from being flagged,
* IPv4 addresses are matched by their octet ranges.

Each match is masked for reporting, so the detector never echoes the full value back.

:func:`apply_guardrails` combines the checks into one decision. If the groundedness score
is below the threshold, the answer is replaced by :data:`INSUFFICIENT_CONTEXT_ANSWER`.
Refusal phrasing is reported but does not replace the answer, because an honest "I don't
know" is a correct response to an unanswerable question.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find enough information in the provided sources to answer this question reliably."
)
ELLIPSIS = "..."
PII_POLICIES: tuple[str, ...] = ("redact", "block", "allow")
_VISIBLE_CHARS = 4


@dataclass(frozen=True)
class PiiFinding:
    """A PII-like match. ``masked`` shows only the last four alphanumeric characters."""

    kind: str
    start: int
    end: int
    masked: str


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of :func:`apply_guardrails`."""

    answer: str
    fallback_used: bool
    reasons: tuple[str, ...]
    pii: tuple[PiiFinding, ...]
    refusal_phrase: str | None
    truncated: bool


def _luhn_valid(digits: str) -> bool:
    total = 0
    for offset, char in enumerate(reversed(digits)):
        value = int(char)
        if offset % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _card_valid(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 13 <= len(digits) <= 19 and _luhn_valid(digits)


def _iban_valid(value: str) -> bool:
    compact = value.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(char, 36)) for char in rearranged)
    return int(numeric) % 97 == 1


def _ssn_valid(value: str) -> bool:
    area, group, serial = value.split("-")
    return area not in ("000", "666") and not area.startswith("9") and group != "00" and serial != "0000"


def _phone_valid(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if value.strip().startswith("+"):
        return 8 <= len(digits) <= 15
    return 10 <= len(digits) <= 15


_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"

_PII_SPECS: tuple[tuple[str, re.Pattern[str], Callable[[str], bool] | None], ...] = (
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), None),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), _ssn_valid),
    (
        "iban",
        re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?(?![A-Za-z0-9])"),
        _iban_valid,
    ),
    ("card", re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?!\d)"), _card_valid),
    ("ipv4", re.compile(rf"(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?![\d.])"), None),
    ("phone", re.compile(r"(?<![\w+])\+?\d[\d ().-]{7,20}\d(?!\w)"), _phone_valid),
)

_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bi (?:don't|do not|cannot|can't|could not|couldn't) (?:know|find|answer|determine|tell)\b",
        r"\bi(?:'m| am) not (?:sure|certain|able to)\b",
        r"\b(?:not|nothing) (?:mentioned|stated|specified|covered|provided|contained|included)"
        r" in the (?:provided |given |available )?(?:context|documents?|sources?|materials?|text)\b",
        r"\b(?:there is )?no (?:information|mention|record|data) (?:about|on|regarding|of)\b",
        r"\bdoes not (?:contain|include|mention|specify|say)\b",
        r"\bunable to (?:find|determine|answer)\b",
    )
)


def _mask(value: str) -> str:
    positions = [index for index, char in enumerate(value) if char.isalnum()]
    visible = set(positions[-_VISIBLE_CHARS:]) if len(positions) > _VISIBLE_CHARS else set()
    return "".join(
        char if (index in visible or not char.isalnum()) else "*" for index, char in enumerate(value)
    )


def find_pii(text: str) -> list[PiiFinding]:
    """PII-like spans in ``text``, in order. Overlapping matches keep the earlier pattern in the table."""
    accepted: list[tuple[int, int, str]] = []
    for kind, pattern, validator in _PII_SPECS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < other_end and other_start < end for other_start, other_end, _ in accepted):
                continue
            if validator is not None and not validator(match.group(0)):
                continue
            accepted.append((start, end, kind))
    accepted.sort()
    return [
        PiiFinding(kind=kind, start=start, end=end, masked=_mask(text[start:end]))
        for start, end, kind in accepted
    ]


def redact_pii(text: str) -> tuple[str, list[PiiFinding]]:
    """``text`` with every PII-like span replaced by ``[REDACTED KIND]``, plus the findings."""
    findings = find_pii(text)
    redacted = text
    for finding in reversed(findings):
        redacted = redacted[: finding.start] + f"[REDACTED {finding.kind.upper()}]" + redacted[finding.end :]
    return redacted, findings


def detect_refusal(text: str) -> str | None:
    """The first refusal or "I don't know" phrase found in ``text``, or ``None``."""
    for pattern in _REFUSAL_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return match.group(0)
    return None


def enforce_max_length(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate ``text`` to at most ``max_chars`` characters, preferring a word boundary.

    Returns the (possibly shortened) text and whether it was truncated. The ellipsis counts
    toward the limit.
    """
    if max_chars <= len(ELLIPSIS):
        raise ValueError(f"max_chars must be greater than {len(ELLIPSIS)}")
    if len(text) <= max_chars:
        return text, False
    limit = max_chars - len(ELLIPSIS)
    cut = text.rfind(" ", 0, limit + 1)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip() + ELLIPSIS, True


def apply_guardrails(
    answer: str,
    groundedness: float,
    *,
    threshold: float = 0.5,
    max_chars: int = 4000,
    pii_policy: str = "redact",
    fallback: str = INSUFFICIENT_CONTEXT_ANSWER,
) -> GuardrailResult:
    """Run every output check and decide what the user should see.

    Order of decisions:

    1. A blank answer is replaced by the fallback.
    2. PII: ``"redact"`` masks it, ``"block"`` replaces the whole answer with the fallback,
       ``"allow"`` leaves it alone.
    3. The answer is truncated to ``max_chars``.
    4. Refusal phrasing is reported.
    5. If ``groundedness`` is below ``threshold``, the answer is replaced by the fallback.
    """
    if pii_policy not in PII_POLICIES:
        raise ValueError(f"pii_policy must be one of {PII_POLICIES}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if not 0.0 <= groundedness <= 1.0:
        raise ValueError("groundedness must be between 0 and 1")
    if not fallback.strip():
        raise ValueError("fallback must not be blank")

    text = (answer or "").strip()
    if not text:
        logger.info("guardrail fallback: empty answer")
        return GuardrailResult(fallback, True, ("empty_answer",), (), None, False)

    reasons: list[str] = []
    findings = find_pii(text)
    if findings and pii_policy == "block":
        reasons.append("pii_detected")
        logger.info("guardrail fallback: %d PII findings", len(findings))
        return GuardrailResult(fallback, True, tuple(reasons), tuple(findings), None, False)
    if findings and pii_policy == "redact":
        text, _ = redact_pii(text)
        reasons.append("pii_redacted")

    text, truncated = enforce_max_length(text, max_chars)
    if truncated:
        reasons.append("truncated")

    refusal = detect_refusal(text)
    if refusal is not None:
        reasons.append("refusal_phrasing")

    if groundedness < threshold:
        reasons.append("low_groundedness")
        logger.info("guardrail fallback: groundedness %.3f below %.3f", groundedness, threshold)
        return GuardrailResult(fallback, True, tuple(reasons), tuple(findings), refusal, truncated)

    return GuardrailResult(text, False, tuple(reasons), tuple(findings), refusal, truncated)
