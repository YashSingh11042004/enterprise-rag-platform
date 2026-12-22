"""Evidence extraction: find the source sentences that best back each claim.

A groundedness score says how well a claim is supported; it does not say where. This module
answers the second question. The source is split into sentences, each sentence is scored
against the claim with :func:`grounding.support.score_support`, and the best sentences are
returned with their positions. That lets a user see the exact passage behind a citation.

Sentences that share no content word with the claim are never returned, so a claim without
evidence gets an empty list rather than an arbitrary sentence.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from grounding.support import score_support
from grounding.verifier import GroundingReport, split_sentences


@dataclass(frozen=True)
class EvidenceSpan:
    """A source sentence that supports a claim.

    ``index`` is the sentence position in the source, counted from zero. ``precision`` is the
    fraction of the claim's content words found in the sentence.
    """

    sentence: str
    index: int
    score: float
    precision: float


def find_evidence(
    claim: str,
    source: str,
    *,
    top_n: int = 1,
    min_score: float = 0.0,
) -> list[EvidenceSpan]:
    """The up to ``top_n`` sentences of ``source`` that best support ``claim``.

    Results are ordered by descending score, and ties go to the earlier sentence. Sentences
    with a score at or below ``min_score``, or with no matching content word, are excluded.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1")

    spans: list[EvidenceSpan] = []
    for index, sentence in enumerate(split_sentences(source)):
        support = score_support(claim, sentence)
        if support.precision == 0.0 or support.score <= min_score:
            continue
        spans.append(
            EvidenceSpan(
                sentence=sentence,
                index=index,
                score=support.score,
                precision=support.precision,
            )
        )
    spans.sort(key=lambda span: (-span.score, span.index))
    return spans[:top_n]


def attach_evidence(
    report: GroundingReport,
    sources: Mapping[int, str] | Sequence[str],
    *,
    top_n: int = 1,
) -> dict[int, list[EvidenceSpan]]:
    """Evidence for every claim in ``report`` that has a source, keyed by claim index.

    The source searched is the one that gave the claim its best support (``evidence``).
    Claims without a source are omitted from the result.
    """
    if isinstance(sources, Mapping):
        lookup = dict(sources)
    else:
        lookup = {number: text for number, text in enumerate(sources, start=1)}

    result: dict[int, list[EvidenceSpan]] = {}
    for item in report.claims:
        if item.evidence is None or item.evidence not in lookup:
            continue
        spans = find_evidence(item.claim.text, str(lookup[item.evidence]), top_n=top_n)
        result[item.claim.index] = spans
    return result
