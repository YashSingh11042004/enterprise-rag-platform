"""Structural checks on the citations in a generated answer.

Given the number of sources that were shown to the model, the checker reports:

``invalid_number`` (error)
    a marker refers to source 0 or to a number above the source count. This is an invented
    citation.
``malformed_marker`` (error)
    a marker has a syntax problem such as ``[0]``, a descending range or a range that is
    too large. The parser records these in :mod:`context.citations`.
``uncited_claim`` (error)
    a factual sentence carries no citation marker at all.
``unused_source`` (warning)
    a source was supplied but no marker in the answer cites it. This is informational,
    because an answer need not use every retrieved passage.

A report is clean when it has no errors.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from context.citations import parse_citation_markers
from grounding.verifier import split_claims, is_factual

logger = logging.getLogger(__name__)

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
KIND_INVALID = "invalid_number"
KIND_MALFORMED = "malformed_marker"
KIND_UNCITED = "uncited_claim"
KIND_UNUSED = "unused_source"


@dataclass(frozen=True)
class CitationIssue:
    """One problem found in the citations."""

    kind: str
    severity: str
    detail: str
    claim_index: int | None = None
    number: int | None = None


@dataclass(frozen=True)
class CitationReport:
    """Result of :func:`check_citations`."""

    source_count: int
    marker_count: int
    cited_numbers: tuple[int, ...]
    invalid_numbers: tuple[int, ...]
    malformed_markers: tuple[str, ...]
    uncited_claims: tuple[int, ...]
    unused_sources: tuple[int, ...]
    issues: tuple[CitationIssue, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> tuple[CitationIssue, ...]:
        """Issues that make the citations unreliable."""
        return tuple(issue for issue in self.issues if issue.severity == SEVERITY_ERROR)

    @property
    def warnings(self) -> tuple[CitationIssue, ...]:
        """Informational issues."""
        return tuple(issue for issue in self.issues if issue.severity == SEVERITY_WARNING)

    @property
    def is_clean(self) -> bool:
        """True when there are no errors."""
        return not self.errors


def check_citations(answer: str, source_count: int) -> CitationReport:
    """Check the citation markers in ``answer`` against ``source_count`` supplied sources.

    Raises ``ValueError`` for a negative source count.
    """
    if source_count < 0:
        raise ValueError("source_count must not be negative")

    markers = parse_citation_markers(answer)
    claims = split_claims(answer)
    issues: list[CitationIssue] = []

    invalid: list[int] = []
    malformed: list[str] = []
    valid_cited: set[int] = set()
    for marker in markers:
        if not marker.is_well_formed:
            malformed.append(marker.raw)
            detail = ", ".join(marker.issues)
            issues.append(CitationIssue(KIND_MALFORMED, SEVERITY_ERROR, f"{marker.raw}: {detail}"))
        for number in marker.numbers:
            if number > source_count:
                if number not in invalid:
                    invalid.append(number)
                issues.append(
                    CitationIssue(
                        KIND_INVALID,
                        SEVERITY_ERROR,
                        f"source [{number}] does not exist (only {source_count} supplied)",
                        number=number,
                    )
                )
            elif marker.is_well_formed:
                valid_cited.add(number)

    uncited: list[int] = []
    for claim in claims:
        if claim.has_markers or not is_factual(claim.text):
            continue
        uncited.append(claim.index)
        issues.append(
            CitationIssue(
                KIND_UNCITED,
                SEVERITY_ERROR,
                "factual sentence has no citation",
                claim_index=claim.index,
            )
        )

    unused = [number for number in range(1, source_count + 1) if number not in valid_cited]
    for number in unused:
        issues.append(
            CitationIssue(KIND_UNUSED, SEVERITY_WARNING, f"source [{number}] is never cited", number=number)
        )

    report = CitationReport(
        source_count=source_count,
        marker_count=len(markers),
        cited_numbers=tuple(sorted(valid_cited)),
        invalid_numbers=tuple(sorted(invalid)),
        malformed_markers=tuple(malformed),
        uncited_claims=tuple(uncited),
        unused_sources=tuple(unused),
        issues=tuple(issues),
    )
    if not report.is_clean:
        logger.debug("citation check found %d errors", len(report.errors))
    return report
