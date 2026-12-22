"""Lexical support scoring: how well a claim is backed by a piece of source text.

For a claim with content tokens C (non-stopwords) and stopwords S, measured against the
set of stemmed source tokens:

* ``precision`` is the fraction of content tokens found in the source. This is the main
  signal: a claim whose content words all appear in the source is well supported.
* ``overlap`` is a stopword-aware overlap: content hits count fully and stopword hits count
  :data:`STOPWORD_WEIGHT` each, so a claim cannot look supported only because it shares
  function words with the source.

The final support score is ``PRECISION_WEIGHT * precision + (1 - PRECISION_WEIGHT) * overlap``.
A claim with no content tokens falls back to its stopword hit rate.

Matching uses light suffix stripping, so "policies" matches "policy" and "reports" matches
"report". Numbers are kept as tokens, so "5 million" is not supported by "3 million".
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from context.citations import strip_citation_markers
from query.lexicon import STOPWORDS

PRECISION_WEIGHT = 0.7
STOPWORD_WEIGHT = 0.25

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:'[^\W\d_]+)*")


@dataclass(frozen=True)
class SupportScore:
    """Support of one claim by one source text."""

    precision: float
    overlap: float
    score: float
    missing_terms: tuple[str, ...]


def claim_tokens(text: str) -> list[str]:
    """Lower-cased tokens of ``text`` with citation markers removed first."""
    return _TOKEN_RE.findall(strip_citation_markers(text).lower())


def stem(word: str) -> str:
    """Light suffix stripping used for matching. Not a linguistic stemmer."""
    if word.isdigit() or "." in word or "," in word:
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def stemmed_vocabulary(text: str) -> set[str]:
    """Set of stemmed tokens found in ``text``."""
    return {stem(token) for token in claim_tokens(text)}


def score_support(claim: str, source: str) -> SupportScore:
    """Score how well ``source`` supports ``claim``.

    Returns a zero score with no missing terms when the claim has no tokens at all.
    """
    tokens = claim_tokens(claim)
    if not tokens:
        return SupportScore(precision=0.0, overlap=0.0, score=0.0, missing_terms=())
    source_terms = stemmed_vocabulary(source)

    content = [token for token in tokens if token not in STOPWORDS]
    functional = [token for token in tokens if token in STOPWORDS]
    content_hits = [token for token in content if stem(token) in source_terms]
    functional_hits = [token for token in functional if stem(token) in source_terms]
    missing = tuple(
        dict.fromkeys(token for token in content if stem(token) not in source_terms)
    )

    if content:
        precision = len(content_hits) / len(content)
    elif functional:
        precision = len(functional_hits) / len(functional)
    else:
        precision = 0.0

    weighted_total = len(content) + STOPWORD_WEIGHT * len(functional)
    weighted_hits = len(content_hits) + STOPWORD_WEIGHT * len(functional_hits)
    overlap = weighted_hits / weighted_total if weighted_total else 0.0

    score = PRECISION_WEIGHT * precision + (1.0 - PRECISION_WEIGHT) * overlap
    return SupportScore(
        precision=round(precision, 4),
        overlap=round(overlap, 4),
        score=round(score, 4),
        missing_terms=missing,
    )


def best_support(claim: str, sources: Iterable[tuple[int, str]]) -> tuple[int | None, SupportScore]:
    """Best-scoring source for ``claim`` among ``(number, text)`` pairs.

    Ties go to the lowest source number, so the result is deterministic.
    """
    best_number: int | None = None
    best = SupportScore(precision=0.0, overlap=0.0, score=0.0, missing_terms=())
    for number, text in sorted(sources, key=lambda item: item[0]):
        candidate = score_support(claim, text)
        if best_number is None or candidate.score > best.score:
            best_number = number
            best = candidate
    return best_number, best
