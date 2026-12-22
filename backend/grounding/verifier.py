"""Claim-level groundedness verification for cited answers.

The answer is split into claims at sentence level. Each line is first treated as a separate
unit (bullets are unwrapped), and then split at sentence boundaries. Common abbreviations
such as "e.g." and "vs." do not end a sentence.

Each factual claim is scored against the sources it cites:

* a claim with citation markers is scored against the cited sources only, and the best
  of them counts. A claim that cites only sources that do not exist gets zero support;
* a claim without markers is scored against every source, so an uncited but correct claim
  is still recognised as grounded (citation_check reports the missing citation separately).

The overall groundedness score is the mean support of the factual claims. Questions,
headings, refusals and pleasantries are not factual and do not lower the score. An answer
with no claims at all scores 0.0. An answer with text but no factual claims scores 1.0,
because nothing in it is unsupported; refusal phrasing is detected by the guardrails.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

from context.citations import cited_numbers, parse_citation_markers, strip_citation_markers
from grounding.support import SupportScore, best_support, claim_tokens
from query.lexicon import STOPWORDS

logger = logging.getLogger(__name__)

DEFAULT_SUPPORT_THRESHOLD = 0.5
_DOT = "\x00"
_ABBREVIATIONS: tuple[str, ...] = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "no.",
    "fig.",
    "approx.",
    "inc.",
    "ltd.",
    "st.",
    "jr.",
    "sr.",
)
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d{1,3}[.)])\s+")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_NON_FACTUAL_RE = re.compile(
    r"^(?:"
    r"i\s*(?:'m|am)?\s*(?:not sure|unable|do not know|don'?t know|not certain)"
    r"|i\s+(?:could not|couldn'?t|cannot|can'?t)\s+(?:find|determine|answer|tell|locate)"
    r"|(?:i'?m\s+)?sorry\b|thanks?\b|thank you\b|please\b|hello\b|hi\b"
    r"|here (?:is|are)\b|in summary\b|overall\b|note:"
    r")",
    re.IGNORECASE,
)

SourceInput = Union[Mapping[int, str], Sequence[str]]


@dataclass(frozen=True)
class Claim:
    """One sentence-level claim from an answer."""

    index: int
    text: str
    cited: tuple[int, ...]
    has_markers: bool


@dataclass(frozen=True)
class ClaimScore:
    """Verification result for one claim.

    ``evidence`` is the source number that gave the best support, or ``None`` when no
    source was available to compare against.
    """

    claim: Claim
    factual: bool
    support: float
    supported: bool
    evidence: int | None
    missing_terms: tuple[str, ...]


@dataclass(frozen=True)
class GroundingReport:
    """Overall groundedness of an answer, with the per-claim detail."""

    score: float
    threshold: float
    claims: tuple[ClaimScore, ...]

    @property
    def factual_claims(self) -> tuple[ClaimScore, ...]:
        """Claims that assert something checkable."""
        return tuple(item for item in self.claims if item.factual)

    @property
    def unsupported(self) -> tuple[ClaimScore, ...]:
        """Factual claims whose best support is under the threshold."""
        return tuple(item for item in self.claims if item.factual and not item.supported)

    @property
    def is_grounded(self) -> bool:
        """True when the overall score reaches the threshold."""
        return self.score >= self.threshold


def _protect_abbreviations(text: str) -> str:
    protected = text
    for abbreviation in _ABBREVIATIONS:
        pattern = re.compile(r"(?<![A-Za-z])" + re.escape(abbreviation), re.IGNORECASE)
        protected = pattern.sub(lambda match: match.group(0).replace(".", _DOT), protected)
    return protected


def _split_line(line: str) -> list[str]:
    protected = _protect_abbreviations(line)
    pieces = _SENTENCE_BREAK_RE.split(protected)
    return [piece.replace(_DOT, ".").strip() for piece in pieces if piece.strip()]


def split_sentences(text: str) -> list[str]:
    """Sentences of ``text`` in order. Lines are split first, bullet markers are removed,
    and abbreviations and decimals do not end a sentence."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = _BULLET_RE.sub("", raw_line).strip()
        if line:
            sentences.extend(_split_line(line))
    return sentences


def split_claims(answer: str) -> list[Claim]:
    """Split ``answer`` into sentence-level claims, in order.

    Bullet markers are removed. Each claim records the valid citation numbers it contains
    and whether it has any marker at all, including malformed ones.
    """
    return [
        Claim(
            index=index,
            text=sentence,
            cited=cited_numbers(sentence),
            has_markers=bool(parse_citation_markers(sentence)),
        )
        for index, sentence in enumerate(split_sentences(answer))
    ]


def is_factual(text: str) -> bool:
    """Heuristic: True when ``text`` asserts something that can be checked against sources.

    Questions, labels ending in a colon, apologies, refusals and fragments with fewer than
    two content words are not factual.
    """
    stripped = strip_citation_markers(text).strip()
    if not stripped or stripped.endswith(("?", ":")):
        return False
    if _NON_FACTUAL_RE.match(stripped):
        return False
    content = [token for token in claim_tokens(stripped) if token not in STOPWORDS]
    return len(content) >= 2


def _normalise_sources(sources: SourceInput) -> dict[int, str]:
    if isinstance(sources, str):
        raise TypeError("sources must be a sequence of texts or a mapping, not a single string")
    if isinstance(sources, Mapping):
        normalised: dict[int, str] = {}
        for key, value in sources.items():
            number = int(key)
            if number < 1:
                raise ValueError("source numbers start at 1")
            normalised[number] = str(value)
        return normalised
    return {number: str(text) for number, text in enumerate(sources, start=1)}


def verify_answer(
    answer: str,
    sources: SourceInput,
    *,
    threshold: float = DEFAULT_SUPPORT_THRESHOLD,
) -> GroundingReport:
    """Score every claim in ``answer`` against ``sources`` and compute the overall groundedness.

    ``sources`` is either a sequence (source ``n`` is element ``n - 1``) or a mapping from
    source number to text. Raises ``ValueError`` for a threshold outside ``[0, 1]``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    source_map = _normalise_sources(sources)
    claims = split_claims(answer)

    scored: list[ClaimScore] = []
    for claim in claims:
        if claim.cited:
            pool = [(number, source_map[number]) for number in claim.cited if number in source_map]
        else:
            pool = list(source_map.items())

        if pool:
            evidence, support = best_support(claim.text, pool)
        else:
            evidence, support = None, SupportScore(0.0, 0.0, 0.0, ())

        scored.append(
            ClaimScore(
                claim=claim,
                factual=is_factual(claim.text),
                support=support.score,
                supported=support.score >= threshold,
                evidence=evidence,
                missing_terms=support.missing_terms,
            )
        )

    if not claims:
        overall = 0.0
    else:
        factual_scores = [item.support for item in scored if item.factual]
        overall = sum(factual_scores) / len(factual_scores) if factual_scores else 1.0

    report = GroundingReport(score=round(overall, 4), threshold=threshold, claims=tuple(scored))
    logger.debug(
        "grounding score %.3f over %d claims (%d unsupported)",
        report.score,
        len(claims),
        len(report.unsupported),
    )
    return report
