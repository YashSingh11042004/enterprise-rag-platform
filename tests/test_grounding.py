"""Tests for the grounding package: claim splitting, lexical support, claim-level
groundedness, citation checks and output guardrails. Everything runs offline."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from grounding.citation_check import (  # noqa: E402
    KIND_INVALID,
    KIND_MALFORMED,
    KIND_UNCITED,
    KIND_UNUSED,
    check_citations,
)
from grounding.guardrails import (  # noqa: E402
    INSUFFICIENT_CONTEXT_ANSWER,
    apply_guardrails,
    detect_refusal,
    enforce_max_length,
    find_pii,
    redact_pii,
)
from grounding.support import score_support, best_support, stem  # noqa: E402
from grounding.verifier import is_factual, split_claims, verify_answer  # noqa: E402

SOURCES = [
    "Refunds are issued within 14 days of delivery.",
    "Shipping to Europe takes five business days.",
]


# ---------------------------------------------------------------------------
# Claim splitting and factual detection
# ---------------------------------------------------------------------------


def test_answer_is_split_into_sentence_claims():
    claims = split_claims("Refunds take 14 days [1]. Shipping is free. Returns are accepted.")
    assert [claim.text for claim in claims] == [
        "Refunds take 14 days [1].",
        "Shipping is free.",
        "Returns are accepted.",
    ]
    assert [claim.index for claim in claims] == [0, 1, 2]


def test_bullets_are_unwrapped_and_each_line_is_a_claim():
    claims = split_claims("- Refunds take 14 days [1]\n* Shipping is free [2]\n\n3. Returns are accepted")
    assert [claim.text for claim in claims] == [
        "Refunds take 14 days [1]",
        "Shipping is free [2]",
        "Returns are accepted",
    ]


def test_abbreviations_and_decimals_do_not_split_sentences():
    claims = split_claims("Use tools, e.g. hammers. Rates are 3.5 percent of revenue.")
    assert [claim.text for claim in claims] == [
        "Use tools, e.g. hammers.",
        "Rates are 3.5 percent of revenue.",
    ]


def test_claim_records_valid_citations_and_marker_presence():
    claim = split_claims("Revenue grew [1] and [2].")[0]
    assert claim.cited == (1, 2)
    assert claim.has_markers
    malformed = split_claims("Revenue grew [0].")[0]
    assert malformed.cited == ()
    assert malformed.has_markers


def test_empty_answer_has_no_claims():
    assert split_claims("   \n  ") == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("What is the refund window?", False),
        ("I could not find this information.", False),
        ("I'm not sure about that.", False),
        ("Here are the details:", False),
        ("Thank you for asking.", False),
        ("Yes.", False),
        ("Revenue grew.", True),
        ("Refunds take 14 days [1].", True),
    ],
)
def test_factual_detection(text, expected):
    assert is_factual(text) is expected


# ---------------------------------------------------------------------------
# Lexical support scoring
# ---------------------------------------------------------------------------


def test_stemmer_conflates_common_inflections():
    assert stem("policies") == "policy"
    assert stem("applies") == "apply"
    assert stem("reports") == "report"
    assert stem("process") == "process"
    assert stem("14") == "14"


def test_fully_supported_claim_scores_near_one():
    support = score_support("Refunds take 14 days", "Refunds take 14 days from delivery.")
    assert support.precision == 1.0
    assert support.score == pytest.approx(1.0)
    assert support.missing_terms == ()


def test_missing_number_lowers_support_and_is_reported():
    claim = "Refunds take 30 days"
    source = "Refunds take 14 days from delivery."
    support = score_support(claim, source)
    assert support.missing_terms == ("30",)
    assert 0.0 < support.score < 1.0
    assert support.score < score_support("Refunds take 14 days", source).score


def test_unrelated_claim_scores_low():
    support = score_support("Shipping to Europe is expensive", "Office kitchen rota for March.")
    assert support.score < 0.3


def test_stopword_only_claim_cannot_look_strongly_supported():
    content_match = score_support("Revenue is high", "Revenue is high")
    stopword_only = score_support("This is the way", "It is the way it is")
    assert content_match.score > stopword_only.score
    assert stopword_only.score <= 1.0


def test_empty_claim_scores_zero():
    support = score_support("...", "any source text")
    assert support.score == 0.0
    assert support.precision == 0.0


def test_best_support_picks_highest_score_and_breaks_ties_by_lowest_number():
    number, support = best_support("Refunds take 14 days", [(1, "unrelated words"), (2, "Refunds take 14 days")])
    assert number == 2
    assert support.score == pytest.approx(1.0)
    tie_number, _ = best_support("alpha beta", [(3, "alpha beta"), (1, "alpha beta")])
    assert tie_number == 1


def test_best_support_with_no_sources_returns_none():
    number, support = best_support("alpha beta", [])
    assert number is None
    assert support.score == 0.0


# ---------------------------------------------------------------------------
# Claim-level groundedness
# ---------------------------------------------------------------------------


def test_fully_supported_cited_answer_is_grounded():
    answer = "Refunds are issued within 14 days [1]. Shipping to Europe takes five business days [2]."
    report = verify_answer(answer, SOURCES, threshold=0.5)
    assert report.score >= 0.8
    assert report.is_grounded
    assert report.unsupported == ()
    assert [item.evidence for item in report.claims] == [1, 2]


def test_unsupported_claim_is_listed_while_supported_claims_stay_clean():
    answer = "Refunds are issued within 14 days [1]. The CEO resigned in 2019 [1]."
    report = verify_answer(answer, SOURCES, threshold=0.5)
    assert len(report.unsupported) == 1
    flagged = report.unsupported[0]
    assert flagged.claim.index == 1
    assert "ceo" in flagged.missing_terms
    assert report.score < 1.0


def test_uncited_claim_is_checked_against_all_sources():
    report = verify_answer("Shipping to Europe takes five business days.", SOURCES)
    item = report.claims[0]
    assert item.claim.cited == ()
    assert item.evidence == 2
    assert item.supported


def test_claim_citing_only_nonexistent_sources_gets_no_support():
    report = verify_answer("Refunds are issued within 14 days [9].", SOURCES)
    item = report.claims[0]
    assert item.evidence is None
    assert item.support == 0.0
    assert not item.supported


def test_overall_score_is_mean_of_factual_claim_support():
    answer = "Refunds are issued within 14 days [1]. The CEO resigned in 2019 [1]."
    report = verify_answer(answer, SOURCES)
    supports = [item.support for item in report.factual_claims]
    assert report.score == pytest.approx(round(sum(supports) / len(supports), 4))


def test_empty_answer_scores_zero_and_no_sources_scores_zero():
    assert verify_answer("", SOURCES).score == 0.0
    assert verify_answer("Refunds take 14 days.", []).score == 0.0


def test_answer_without_factual_claims_scores_one():
    report = verify_answer("I don't know.", SOURCES)
    assert report.score == 1.0
    assert report.factual_claims == ()


def test_mapping_sources_are_equivalent_to_sequences():
    answer = "Shipping to Europe takes five business days [2]."
    as_sequence = verify_answer(answer, SOURCES)
    as_mapping = verify_answer(answer, {1: SOURCES[0], 2: SOURCES[1]})
    assert as_sequence.score == as_mapping.score


def test_verifier_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        verify_answer("Revenue grew.", SOURCES, threshold=1.5)
    with pytest.raises(TypeError):
        verify_answer("Revenue grew.", "a single string")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        verify_answer("Revenue grew.", {0: "text"})


def test_grounding_report_threshold_controls_grounded_flag():
    answer = "Refunds are issued within 14 days [1]."
    strict = verify_answer(answer, SOURCES, threshold=0.999)
    lenient = verify_answer(answer, SOURCES, threshold=0.1)
    assert lenient.is_grounded
    assert lenient.threshold == 0.1
    assert strict.score == lenient.score
    assert strict.is_grounded == (strict.score >= 0.999)


# ---------------------------------------------------------------------------
# Citation checks
# ---------------------------------------------------------------------------


def test_clean_citations_produce_clean_report():
    report = check_citations("Refunds take 14 days [1]. Shipping takes five days [2].", 2)
    assert report.is_clean
    assert report.cited_numbers == (1, 2)
    assert report.invalid_numbers == ()
    assert report.uncited_claims == ()
    assert report.unused_sources == ()
    assert report.marker_count == 2


def test_invented_citation_numbers_are_reported_as_errors():
    report = check_citations("Refunds take 14 days [3].", 2)
    assert report.invalid_numbers == (3,)
    assert not report.is_clean
    assert any(issue.kind == KIND_INVALID and issue.number == 3 for issue in report.errors)


def test_malformed_markers_are_reported_with_their_raw_text():
    report = check_citations("Refunds take 14 days [0].", 2)
    assert report.malformed_markers == ("[0]",)
    assert any(issue.kind == KIND_MALFORMED for issue in report.errors)


def test_uncited_factual_sentence_is_flagged_by_claim_index():
    report = check_citations("Refunds take 14 days. Shipping takes five days [2].", 2)
    assert report.uncited_claims == (0,)
    issue = next(issue for issue in report.errors if issue.kind == KIND_UNCITED)
    assert issue.claim_index == 0


def test_refusal_sentences_are_not_flagged_as_uncited():
    report = check_citations("I could not find that information in the sources.", 1)
    assert report.uncited_claims == ()
    assert report.is_clean
    assert report.unused_sources == (1,)


def test_unused_sources_are_warnings_and_do_not_fail_the_check():
    report = check_citations("Refunds take 14 days [1].", 3)
    assert report.unused_sources == (2, 3)
    assert report.is_clean
    assert {issue.kind for issue in report.warnings} == {KIND_UNUSED}


def test_zero_sources_makes_every_factual_claim_uncited_and_every_marker_invalid():
    report = check_citations("Refunds take 14 days [1].", 0)
    assert report.invalid_numbers == (1,)
    assert not report.is_clean


def test_citation_check_rejects_negative_source_count():
    with pytest.raises(ValueError):
        check_citations("text", -1)


# ---------------------------------------------------------------------------
# PII detection and redaction
# ---------------------------------------------------------------------------


def test_email_is_detected_and_masked():
    findings = find_pii("Contact jane.doe@example.com for details")
    assert [finding.kind for finding in findings] == ["email"]
    assert "jane" not in findings[0].masked
    assert "*" in findings[0].masked


def test_card_number_is_detected_only_when_luhn_valid():
    assert [f.kind for f in find_pii("Card 4111 1111 1111 1111 on file")] == ["card"]
    assert find_pii("Card 4111 1111 1111 1112 on file") == []


def test_card_mask_keeps_only_last_four_digits():
    finding = find_pii("4111 1111 1111 1111")[0]
    assert finding.masked == "**** **** **** 1111"


def test_iban_is_detected_only_when_mod97_valid():
    assert [f.kind for f in find_pii("IBAN GB82WEST12345698765432 here")] == ["iban"]
    assert find_pii("IBAN GB82WEST12345698765433 here") == []


def test_us_ssn_rejects_reserved_area_numbers():
    assert [f.kind for f in find_pii("SSN 123-45-6789")] == ["ssn"]
    assert find_pii("SSN 000-12-3456") == []
    assert find_pii("SSN 666-12-3456") == []


def test_phone_requires_enough_digits_and_dates_are_not_flagged():
    assert [f.kind for f in find_pii("Call +1 415 555 0132 today")] == ["phone"]
    assert find_pii("Released on 2026-12-22 as planned") == []


def test_ipv4_address_is_detected_but_version_numbers_are_not():
    assert [f.kind for f in find_pii("Server at 10.0.0.1 is up")] == ["ipv4"]
    assert find_pii("Upgraded to version 1.2.3 today") == []


def test_overlapping_matches_are_reported_once():
    findings = find_pii("4111 1111 1111 1111")
    assert len(findings) == 1


def test_redact_pii_replaces_each_span_with_a_label():
    redacted, findings = redact_pii("Mail a@b.co or call +1 415 555 0132.")
    assert "a@b.co" not in redacted
    assert "[REDACTED EMAIL]" in redacted
    assert "[REDACTED PHONE]" in redacted
    assert len(findings) == 2


# ---------------------------------------------------------------------------
# Refusal phrasing and length
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I don't know the answer based on these documents.",
        "The document does not mention pricing.",
        "The provided context does not contain that detail.",
        "I could not find information about it.",
        "No information about pricing was found.",
        "I'm not sure, sorry.",
    ],
)
def test_refusal_phrasing_is_detected(text):
    assert detect_refusal(text) is not None


def test_ordinary_factual_text_is_not_a_refusal():
    assert detect_refusal("Revenue grew by five percent in 2025.") is None


def test_enforce_max_length_prefers_word_boundaries():
    assert enforce_max_length("one two three four five", 12) == ("one two...", True)
    assert enforce_max_length("short", 10) == ("short", False)


def test_enforce_max_length_falls_back_to_hard_cut_without_spaces():
    assert enforce_max_length("abcdefghijklmnop", 10) == ("abcdefg...", True)


@pytest.mark.parametrize("limit", range(4, 30))
def test_enforce_max_length_never_exceeds_limit(limit):
    text = "The quarterly report shows steady growth in every region we serve."
    result, truncated = enforce_max_length(text, limit)
    assert len(result) <= limit
    assert truncated is (len(text) > limit)


def test_enforce_max_length_rejects_tiny_limits():
    with pytest.raises(ValueError):
        enforce_max_length("text", 3)


# ---------------------------------------------------------------------------
# Guardrail decisions and the insufficient-context fallback
# ---------------------------------------------------------------------------


def test_grounded_answer_passes_through_unchanged():
    result = apply_guardrails("Refunds take 14 days [1].", 0.9)
    assert result.answer == "Refunds take 14 days [1]."
    assert not result.fallback_used
    assert result.reasons == ()


def test_low_groundedness_triggers_insufficient_context_fallback():
    result = apply_guardrails("The CEO resigned in 2019.", 0.2, threshold=0.5)
    assert result.fallback_used
    assert result.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert "low_groundedness" in result.reasons


def test_groundedness_equal_to_threshold_is_accepted():
    result = apply_guardrails("Refunds take 14 days [1].", 0.5, threshold=0.5)
    assert not result.fallback_used


def test_custom_fallback_text_is_used():
    result = apply_guardrails("Unsupported.", 0.0, fallback="Please contact support.")
    assert result.answer == "Please contact support."


def test_blank_answer_gets_fallback_with_empty_reason():
    result = apply_guardrails("   ", 1.0)
    assert result.fallback_used
    assert result.reasons == ("empty_answer",)


def test_pii_is_redacted_by_default_and_findings_are_reported():
    result = apply_guardrails("Email jane@example.com for refunds.", 0.9)
    assert "[REDACTED EMAIL]" in result.answer
    assert "jane@example.com" not in result.answer
    assert "pii_redacted" in result.reasons
    assert len(result.pii) == 1
    assert not result.fallback_used


def test_pii_block_policy_replaces_the_whole_answer():
    result = apply_guardrails("Email jane@example.com for refunds.", 0.9, pii_policy="block")
    assert result.fallback_used
    assert result.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert result.reasons == ("pii_detected",)


def test_pii_allow_policy_keeps_text_but_still_reports_findings():
    result = apply_guardrails("Email jane@example.com for refunds.", 0.9, pii_policy="allow")
    assert "jane@example.com" in result.answer
    assert len(result.pii) == 1
    assert "pii_redacted" not in result.reasons


def test_refusal_is_reported_but_does_not_replace_a_grounded_answer():
    result = apply_guardrails("I don't know based on the documents.", 0.9)
    assert not result.fallback_used
    assert result.refusal_phrase is not None
    assert "refusal_phrasing" in result.reasons


def test_overlong_answer_is_truncated_and_reported():
    long_answer = "Refunds are issued within fourteen days of delivery. " * 10
    result = apply_guardrails(long_answer, 0.9, max_chars=60)
    assert result.truncated
    assert "truncated" in result.reasons
    assert len(result.answer) <= 60


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pii_policy": "delete"},
        {"threshold": 2.0},
        {"fallback": "   "},
    ],
)
def test_guardrails_validate_arguments(kwargs):
    with pytest.raises(ValueError):
        apply_guardrails("Revenue grew.", 0.9, **kwargs)


def test_guardrails_reject_groundedness_outside_unit_interval():
    with pytest.raises(ValueError):
        apply_guardrails("Revenue grew.", 1.2)


def test_end_to_end_verification_citation_check_and_guardrails():
    answer = (
        "Refunds are issued within 14 days [1]. "
        "The CEO resigned in 2019 [1]. "
        "Shipping to Europe takes five business days [2]."
    )
    report = verify_answer(answer, SOURCES, threshold=0.5)
    citations = check_citations(answer, len(SOURCES))
    decision = apply_guardrails(answer, report.score, threshold=0.9)
    assert len(report.unsupported) == 1
    assert citations.is_clean
    assert decision.fallback_used
    assert decision.answer == INSUFFICIENT_CONTEXT_ANSWER


# ---------------------------------------------------------------------------
# Evidence extraction
# ---------------------------------------------------------------------------

from grounding.evidence import attach_evidence, find_evidence  # noqa: E402
from grounding.numeric_check import check_numbers, extract_numbers  # noqa: E402
from grounding.summary import (  # noqa: E402
    STATUS_FALLBACK,
    STATUS_OK,
    STATUS_REVIEW,
    summarize_grounding,
)


def test_find_evidence_returns_the_best_matching_sentence_with_its_index():
    source = "Shipping is free. Refunds are issued within fourteen days. Office rota is weekly."
    spans = find_evidence("refund window fourteen days", source, top_n=1)
    assert len(spans) == 1
    assert spans[0].sentence == "Refunds are issued within fourteen days."
    assert spans[0].index == 1
    assert spans[0].precision > 0.0


def test_find_evidence_ranks_several_sentences_and_respects_top_n():
    source = "Refunds take fourteen days. Refunds need a receipt. Shipping is free."
    spans = find_evidence("refunds take fourteen days", source, top_n=2)
    assert [span.index for span in spans][0] == 0
    assert len(spans) == 2


def test_find_evidence_excludes_sentences_without_content_overlap():
    assert find_evidence("quarterly revenue", "Office rota is weekly.") == []


def test_find_evidence_min_score_filters_weak_matches():
    source = "Refunds take fourteen days. Revenue grew."
    claim = "refunds fourteen days cancelled"  # the best sentence scores 0.75
    assert find_evidence(claim, source, min_score=0.5) != []
    assert find_evidence(claim, source, min_score=0.9) == []


def test_find_evidence_validates_arguments_and_handles_empty_source():
    assert find_evidence("refunds", "") == []
    with pytest.raises(ValueError):
        find_evidence("refunds", "text", top_n=0)
    with pytest.raises(ValueError):
        find_evidence("refunds", "text", min_score=2.0)


def test_attach_evidence_uses_the_source_that_supported_each_claim():
    answer = "Refunds are issued within 14 days [1]. Shipping to Europe takes five business days [2]."
    sources = ["Refunds are issued within 14 days of delivery.", "Shipping to Europe takes five business days."]
    report = verify_answer(answer, sources)
    evidence = attach_evidence(report, sources)
    assert set(evidence) == {0, 1}
    assert evidence[1][0].sentence == "Shipping to Europe takes five business days."


def test_attach_evidence_omits_claims_without_a_source():
    report = verify_answer("Refunds take 14 days [9].", ["Refunds take 14 days."])
    assert attach_evidence(report, {1: "Refunds take 14 days."}) == {}


# ---------------------------------------------------------------------------
# Numeric consistency
# ---------------------------------------------------------------------------


def test_extract_numbers_understands_scales_currency_units_and_words():
    mentions = extract_numbers("Revenue was $1.5 million, up 20% over two weeks in 2019 and 5,000,000 units.")
    values = [(m.value, m.unit) for m in mentions]
    assert values == [
        (1_500_000.0, "currency"),
        (20.0, "percent"),
        (2.0, "week"),
        (2019.0, None),
        (5_000_000.0, None),
    ]


def test_extract_numbers_ignores_numbers_inside_identifiers():
    assert extract_numbers("Release v1.2 uses port 8080") == [] or all(
        m.raw != "1.2" for m in extract_numbers("Release v1.2")
    )


def test_word_numbers_need_a_unit_to_count():
    assert extract_numbers("one of the policies") == []
    assert extract_numbers("two weeks")[0].value == 2.0


def test_matching_quantity_is_supported_and_mismatched_quantity_is_flagged():
    supported = check_numbers("Refunds take 14 days", "Refunds take 14 days from delivery.")
    assert supported.all_matched
    flagged = check_numbers("Refunds take 30 days", "Refunds take 14 days from delivery.")
    assert not flagged.all_matched
    assert flagged.unmatched[0].value == 30.0


def test_scale_words_match_plain_digits_in_the_source():
    check = check_numbers("Revenue reached $1.5 million", "Revenue was 1,500,000 dollars")
    assert check.all_matched


def test_unit_mismatch_is_flagged_but_missing_unit_is_compatible():
    assert not check_numbers("two weeks", "14 days").all_matched
    assert check_numbers("14 days", "The window is 14.").all_matched


def test_claim_without_numbers_passes_the_numeric_check():
    check = check_numbers("Refunds are fast", "Refunds take 14 days")
    assert check.claimed == ()
    assert check.all_matched


# ---------------------------------------------------------------------------
# Grounding summary
# ---------------------------------------------------------------------------

SUMMARY_SOURCES = [
    "Refunds are issued within 14 days of delivery.",
    "Shipping to Europe takes five business days.",
]


def test_clean_answer_summarises_as_ok():
    answer = "Refunds are issued within 14 days [1]. Shipping to Europe takes five business days [2]."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score)
    summary = summarize_grounding(grounding, citations, guardrail)
    assert summary.status == STATUS_OK
    assert summary.unsupported_claims == ()
    assert summary.factual_claims == 2


def test_unsupported_claim_marks_the_answer_for_review_with_a_short_preview():
    answer = "Refunds are issued within 14 days [1]. The CEO resigned in 2019 [1]."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score, threshold=0.2)
    summary = summarize_grounding(grounding, citations, guardrail)
    assert summary.status == STATUS_REVIEW
    assert summary.unsupported_claims == ("The CEO resigned in 2019 [1].",)


def test_citation_errors_are_counted_by_kind():
    answer = "Refunds are issued within 14 days [7]. Shipping takes five business days [0]."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score, threshold=0.2)
    summary = summarize_grounding(grounding, citations, guardrail)
    assert summary.status == STATUS_REVIEW
    assert summary.citation_errors == {"invalid_number": 1, "malformed_marker": 1}


def test_fallback_takes_precedence_over_other_status_reasons():
    answer = "The CEO resigned in 2019."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score, threshold=0.5)
    summary = summarize_grounding(grounding, citations, guardrail)
    assert summary.status == STATUS_FALLBACK
    assert summary.fallback_used


def test_summary_records_pii_kinds_without_values_and_serialises_to_plain_types():
    answer = "Contact jane@example.com about the refund of 14 days [1]."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score, threshold=0.0)
    summary = summarize_grounding(grounding, citations, guardrail)
    data = summary.to_dict()
    assert data["pii_kinds"] == {"email": 1}
    assert "jane" not in repr(data)
    assert isinstance(data["unsupported_claims"], list)
    assert isinstance(data["guardrail_reasons"], list)


def test_refusal_is_flagged_in_the_summary():
    answer = "I don't know based on these documents."
    grounding = verify_answer(answer, SUMMARY_SOURCES)
    citations = check_citations(answer, 2)
    guardrail = apply_guardrails(answer, grounding.score)
    assert summarize_grounding(grounding, citations, guardrail).refusal
