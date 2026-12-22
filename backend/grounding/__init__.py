"""Answer grounding: claim verification, citation checks and output guardrails.

Standard library only. Support scoring is lexical, so it measures whether the words of a
claim appear in the cited text. It does not establish semantic entailment, which is why the
guardrails treat it as a threshold check rather than a proof.
"""
from grounding.citation_check import CitationIssue, CitationReport, check_citations
from grounding.guardrails import (
    INSUFFICIENT_CONTEXT_ANSWER,
    GuardrailResult,
    PiiFinding,
    apply_guardrails,
    detect_refusal,
    enforce_max_length,
    find_pii,
    redact_pii,
)
from grounding.evidence import EvidenceSpan, attach_evidence, find_evidence
from grounding.numeric_check import NumericCheck, NumericMention, check_numbers, extract_numbers
from grounding.summary import GroundingSummary, summarize_grounding
from grounding.support import SupportScore, best_support, score_support
from grounding.verifier import (
    Claim,
    ClaimScore,
    GroundingReport,
    is_factual,
    split_claims,
    split_sentences,
    verify_answer,
)

__all__ = [
    "Claim",
    "ClaimScore",
    "CitationIssue",
    "CitationReport",
    "EvidenceSpan",
    "GroundingReport",
    "GroundingSummary",
    "GuardrailResult",
    "INSUFFICIENT_CONTEXT_ANSWER",
    "NumericCheck",
    "NumericMention",
    "PiiFinding",
    "SupportScore",
    "apply_guardrails",
    "attach_evidence",
    "best_support",
    "check_citations",
    "check_numbers",
    "detect_refusal",
    "enforce_max_length",
    "extract_numbers",
    "find_evidence",
    "find_pii",
    "is_factual",
    "redact_pii",
    "score_support",
    "split_claims",
    "split_sentences",
    "summarize_grounding",
    "verify_answer",
]
