"""One serialisable record that combines the grounding, citation and guardrail results.

Logs, dashboards and API responses need a compact view of an answer's quality. The summary
turns the three detailed reports into a flat dictionary and a single status:

``ok``
    the answer is grounded, its citations are clean and no fallback was used.
``needs_review``
    the answer was returned, but at least one factual claim is unsupported, a citation is
    invalid or malformed, or a factual sentence is uncited.
``fallback``
    the guardrails replaced the answer with the insufficient-context message.

The summary never contains raw PII. Only the PII kinds and counts are recorded, and claim
text is shortened.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from grounding.citation_check import CitationReport
from grounding.guardrails import GuardrailResult, redact_pii
from grounding.verifier import GroundingReport

STATUS_OK = "ok"
STATUS_REVIEW = "needs_review"
STATUS_FALLBACK = "fallback"
CLAIM_PREVIEW_CHARS = 160


@dataclass(frozen=True)
class GroundingSummary:
    """Flat summary of one answer's verification."""

    status: str
    groundedness: float
    grounded: bool
    factual_claims: int
    unsupported_claims: tuple[str, ...]
    citation_errors: dict[str, int]
    citation_warnings: dict[str, int]
    fallback_used: bool
    guardrail_reasons: tuple[str, ...]
    pii_kinds: dict[str, int] = field(default_factory=dict)
    refusal: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serialisable dictionary."""
        return {
            "status": self.status,
            "groundedness": self.groundedness,
            "grounded": self.grounded,
            "factual_claims": self.factual_claims,
            "unsupported_claims": list(self.unsupported_claims),
            "citation_errors": dict(self.citation_errors),
            "citation_warnings": dict(self.citation_warnings),
            "fallback_used": self.fallback_used,
            "guardrail_reasons": list(self.guardrail_reasons),
            "pii_kinds": dict(self.pii_kinds),
            "refusal": self.refusal,
        }


def _preview(text: str) -> str:
    redacted, _ = redact_pii(text)
    collapsed = " ".join(redacted.split())
    if len(collapsed) <= CLAIM_PREVIEW_CHARS:
        return collapsed
    return collapsed[: CLAIM_PREVIEW_CHARS - 3].rstrip() + "..."


def summarize_grounding(
    grounding: GroundingReport,
    citations: CitationReport,
    guardrail: GuardrailResult,
) -> GroundingSummary:
    """Combine the three reports into a :class:`GroundingSummary`.

    The status is ``fallback`` whenever the guardrails replaced the answer. Otherwise it is
    ``needs_review`` when there are unsupported factual claims or citation errors, and ``ok``
    when neither is present.
    """
    unsupported = tuple(_preview(item.claim.text) for item in grounding.unsupported)
    error_counts = Counter(issue.kind for issue in citations.errors)
    warning_counts = Counter(issue.kind for issue in citations.warnings)
    pii_counts = Counter(finding.kind for finding in guardrail.pii)

    if guardrail.fallback_used:
        status = STATUS_FALLBACK
    elif unsupported or not citations.is_clean:
        status = STATUS_REVIEW
    else:
        status = STATUS_OK

    return GroundingSummary(
        status=status,
        groundedness=grounding.score,
        grounded=grounding.is_grounded,
        factual_claims=len(grounding.factual_claims),
        unsupported_claims=unsupported,
        citation_errors=dict(sorted(error_counts.items())),
        citation_warnings=dict(sorted(warning_counts.items())),
        fallback_used=guardrail.fallback_used,
        guardrail_reasons=guardrail.reasons,
        pii_kinds=dict(sorted(pii_counts.items())),
        refusal=guardrail.refusal_phrase is not None,
    )
