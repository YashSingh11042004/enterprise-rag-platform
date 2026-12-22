"""Tests for the query understanding package: normalization, intent, decomposition,
expansion, edit distance and reciprocal rank fusion. Everything runs offline."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from query.decompose import decompose_question  # noqa: E402
from query.edit_distance import (  # noqa: E402
    Vocabulary,
    edit_distance,
    max_distance_for,
    within_distance,
)
from query.expansion import ExpansionConfig, expand_query, plural_of, singular_of, term_variants  # noqa: E402
from query.fusion import reciprocal_rank_fusion  # noqa: E402
from query.intent import Intent, IntentRule, classify_intent  # noqa: E402
from query.normalize import (  # noqa: E402
    expand_abbreviations,
    fold_unicode,
    normalize_query,
    strip_accents,
    tokenize,
)


# ---------------------------------------------------------------------------
# Edit distance and bounded thresholds
# ---------------------------------------------------------------------------


def test_edit_distance_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("flaw", "lawn") == 2
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance("same", "same") == 0


def test_edit_distance_bound_returns_cap_when_exceeded():
    assert edit_distance("kitten", "sitting", max_distance=1) == 2
    assert edit_distance("kitten", "sitting", max_distance=3) == 3
    assert edit_distance("abcdef", "a", max_distance=2) == 3


def test_edit_distance_length_gap_short_circuits():
    assert edit_distance("a", "abcdefghijklmnop", max_distance=2) == 3


def test_edit_distance_transposition_counts_as_one_edit_only_when_enabled():
    assert edit_distance("teh", "the") == 2
    assert edit_distance("teh", "the", transpositions=True) == 1
    assert within_distance("recieve", "receive", 1)
    assert not within_distance("recieve", "receive", 0)


def test_edit_distance_rejects_negative_bound():
    with pytest.raises(ValueError):
        edit_distance("a", "b", max_distance=-1)


@pytest.mark.parametrize(
    "word, bound",
    [("cat", 0), ("the", 0), ("cats", 1), ("refund", 1), ("shipping", 2), ("authentication", 2)],
)
def test_max_distance_for_scales_with_length(word, bound):
    assert max_distance_for(word) == bound


def test_vocabulary_candidates_are_bounded_and_ranked_by_distance_then_frequency():
    vocab = Vocabulary(["shipping", "shipment", "shipper", "shipping", "ship", "pipeline"])
    found = vocab.candidates("shiping", max_distance=2)
    names = [name for name, _ in found]
    assert names[0] == "shipping"
    assert ("pipeline", 2) not in found
    assert all(distance <= 2 for _, distance in found)
    assert "ship" not in names


def test_vocabulary_best_returns_none_when_two_candidates_tie():
    vocab = Vocabulary(["bland", "blend"])
    # "blind" is one substitution from both words, with equal frequency: ambiguous.
    assert vocab.best("blind") is None


def test_vocabulary_best_prefers_more_frequent_candidate_on_equal_distance():
    vocab = Vocabulary(["blend"])
    vocab.add("bland", count=3)
    assert vocab.best("blind") == "bland"


def test_vocabulary_ignores_blank_words_and_counts_repeats():
    vocab = Vocabulary(["  ", "Refund", "refund"])
    assert len(vocab) == 1
    assert vocab.frequency("REFUND") == 2
    assert "refund" in vocab
    assert vocab.words() == ["refund"]
    with pytest.raises(ValueError):
        vocab.add("refund", count=0)


def test_vocabulary_never_returns_the_word_itself():
    vocab = Vocabulary(["policy"])
    assert vocab.candidates("policy") == []


# ---------------------------------------------------------------------------
# Normalization: unicode, case, abbreviations, stopwords, typos
# ---------------------------------------------------------------------------


def test_fold_unicode_handles_typographic_quotes_dashes_and_invisible_characters():
    assert fold_unicode("What\u2019s the \u201crefund\u201d\u2014policy?") == "What's the \"refund\"-policy?"
    assert fold_unicode("re\u200bfund\u00a0policy") == "refund policy"


def test_strip_accents_removes_combining_marks():
    assert strip_accents("Caf\u00e9 r\u00e9sum\u00e9") == "Cafe resume"


def test_tokenize_lowercases_and_drops_possessive_s():
    assert tokenize("The Company's Policy, v2.1!") == ["the", "company", "policy", "v2", "1"]
    assert tokenize("don't stop") == ["don't", "stop"]


def test_normalize_handles_curly_quotes_and_case():
    result = normalize_query("What\u2019s the Company\u2019s REFUND policy?")
    assert result.tokens == ("what", "the", "company", "refund", "policy")
    assert result.text == "what the company refund policy"


def test_normalize_expands_dotted_and_plain_abbreviations():
    result = normalize_query("KPI targets, e.g. the SLA for the API")
    assert ("kpi", "key performance indicator") in result.expansions
    assert ("e.g.", "for example") in result.expansions
    assert "key performance indicator" in result.text
    assert "service level agreement" in result.text
    assert "application programming interface" in result.text


def test_abbreviation_is_not_matched_inside_a_longer_word():
    result = normalize_query("my therapist")
    assert result.expansions == ()
    assert result.tokens == ("my", "therapist")


def test_expand_abbreviations_returns_applied_pairs_only():
    text, applied = expand_abbreviations("check the db config")
    assert text == "check the database configuration"
    assert {key for key, _ in applied} == {"db", "config"}


def test_abbreviation_expansion_can_be_disabled():
    result = normalize_query("kpi report", expand_abbreviation_terms=False)
    assert result.expansions == ()
    assert result.tokens == ("kpi", "report")


def test_typo_is_corrected_against_vocabulary_within_bound():
    vocab = Vocabulary(["refund", "policy", "shipping"])
    result = normalize_query("refnud polcy", vocabulary=vocab)
    assert result.text == "refund policy"
    assert [(c.original, c.corrected, c.distance) for c in result.corrections] == [
        ("refnud", "refund", 1),
        ("polcy", "policy", 1),
    ]


def test_typo_correction_respects_length_dependent_bound():
    vocab = Vocabulary(["shipping"])
    # "shiping" (7 letters) is one edit away and is corrected.
    assert normalize_query("shiping", vocabulary=vocab).text == "shipping"
    # "shppng" (6 letters) is two edits away, beyond the single edit allowed for that length.
    assert normalize_query("shppng", vocabulary=vocab).text == "shppng"


def test_short_words_and_numbers_are_never_corrected():
    vocab = Vocabulary(["the", "cat", "mp3"])
    result = normalize_query("teh cta mp4", vocabulary=vocab)
    assert result.text == "teh cta mp4"
    assert result.corrections == ()


def test_expansion_words_are_protected_from_typo_correction():
    # "retrieval" is two edits from "retrieve", so without protection it would be rewritten.
    vocab = Vocabulary(["retrieve"])
    result = normalize_query("rag pipeline", vocabulary=vocab)
    assert "retrieval augmented generation pipeline" == result.text
    assert result.corrections == ()
    unprotected = normalize_query("retrieval", vocabulary=vocab, expand_abbreviation_terms=False)
    assert unprotected.text == "retrieve"


def test_stopwords_are_flagged_but_negations_survive_removal():
    result = normalize_query("what is not covered by the policy", remove_stopwords=True)
    assert "not" in result.tokens
    assert "covered" in result.tokens
    assert "what" not in result.tokens
    assert result.content_terms == ("not", "covered", "policy")


def test_default_normalization_keeps_stopwords_in_tokens():
    result = normalize_query("what is the policy")
    assert result.tokens == ("what", "is", "the", "policy")
    assert result.content_terms == ("policy",)


def test_blank_query_normalizes_to_empty_result():
    result = normalize_query("   \u200b  ")
    assert result.is_empty
    assert result.text == ""


def test_normalize_rejects_non_string_input():
    with pytest.raises(TypeError):
        normalize_query(None)  # type: ignore[arg-type]


def test_accent_stripping_is_opt_in():
    assert normalize_query("Caf\u00e9").text == "caf\u00e9"
    assert normalize_query("Caf\u00e9", strip_accent_marks=True).text == "cafe"


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question, expected, rule",
    [
        ("Compare the basic plan with the premium plan", Intent.COMPARISON, "comparison.versus"),
        ("Basic versus premium support?", Intent.COMPARISON, "comparison.versus"),
        ("Summarize the quarterly report", Intent.SUMMARY, "summary.request"),
        ("What is this document about?", Intent.SUMMARY, "summary.about"),
        ("How do I reset my password?", Intent.PROCEDURE, "procedure.how_to"),
        ("What are the steps to reset a password?", Intent.PROCEDURE, "procedure.steps"),
        ("How many days of leave do employees get?", Intent.NUMERIC, "numeric.quantity"),
        ("What is 15% of the budget?", Intent.NUMERIC, "numeric.unit"),
        ("List all the office locations", Intent.LIST, "list.enumerate"),
        ("Who is the CEO?", Intent.FACTOID, None),
    ],
)
def test_intent_rules_select_expected_label(question, expected, rule):
    result = classify_intent(question)
    assert result.intent is expected
    assert result.rule == rule


def test_intent_explanation_names_the_rule_and_matched_text():
    result = classify_intent("Summarize the quarterly report")
    assert "summary.request" in result.explanation
    assert result.matched_text == "Summarize"
    assert "summary" in result.explanation


def test_default_intent_explains_that_nothing_matched():
    result = classify_intent("Who is the CEO?")
    assert result.rule is None
    assert result.fired_rules == ()
    assert "default" in result.explanation
    assert result.confidence < 0.5


def test_comparison_wins_over_procedure_when_both_fire():
    result = classify_intent("How does pricing differ between the free and paid tiers?")
    assert result.intent is Intent.COMPARISON
    assert "procedure.how_to" in result.fired_rules
    assert "comparison.differ" in result.fired_rules


def test_tie_between_procedure_and_numeric_goes_to_priority_order():
    result = classify_intent("How many steps are in the onboarding process?")
    assert result.scores["procedure"] == result.scores["numeric"] == 3
    assert result.intent is Intent.PROCEDURE


def test_list_what_are_is_outweighed_by_procedure_steps():
    result = classify_intent("What are the steps to reset a password?")
    assert result.scores["list"] == 2
    assert result.intent is Intent.PROCEDURE


def test_confidence_stays_within_bounds_and_is_full_for_a_single_strong_rule():
    strong = classify_intent("How many employees are there?")
    assert strong.confidence == 1.0
    weak = classify_intent("What are the main locations?")
    assert 0.0 < weak.confidence <= 1.0


def test_intent_rejects_blank_question():
    with pytest.raises(ValueError):
        classify_intent("   ")


def test_custom_rules_replace_the_default_table():
    custom = (
        IntentRule(
            name="custom.refund",
            intent=Intent.LIST,
            pattern=re.compile(r"\brefund\b", re.IGNORECASE),
            weight=2,
        ),
    )
    result = classify_intent("Refund details please", rules=custom)
    assert result.intent is Intent.LIST
    assert result.rule == "custom.refund"


def test_intent_rule_requires_positive_weight():
    with pytest.raises(ValueError):
        IntentRule(name="bad", intent=Intent.LIST, pattern=re.compile("x"), weight=0)


# ---------------------------------------------------------------------------
# Compound question decomposition
# ---------------------------------------------------------------------------


def test_question_marks_split_into_separate_questions():
    result = decompose_question("What is the capital of France? Who is the president?")
    assert result.questions == ["What is the capital of France?", "Who is the president?"]
    assert result.parts[1].split_on == "question_mark"
    assert result.is_compound


def test_and_also_splits_and_copies_the_question_frame_onto_the_fragment():
    result = decompose_question("What is the refund policy and also the shipping time?")
    assert result.questions == ["What is the refund policy?", "What is the shipping time?"]
    assert result.parts[1].split_on == "and_also"


def test_conjunction_with_a_question_clause_splits_without_and_also():
    result = decompose_question("What is the revenue and how does pricing work?")
    assert result.questions == ["What is the revenue?", "How does pricing work?"]
    assert result.parts[1].split_on == "conjunction"


def test_plain_and_between_noun_phrases_is_not_split():
    result = decompose_question("Who is the CEO and the CFO?")
    assert not result.is_compound
    assert result.questions == ["Who is the CEO and the CFO?"]


def test_and_also_without_a_framed_right_hand_side_is_left_whole():
    result = decompose_question("Explain the setup and also the pricing options")
    assert not result.is_compound


def test_conjunction_inside_double_quotes_is_ignored():
    result = decompose_question('Explain "rock and roll" history and what is the origin?')
    assert result.questions == ['Explain "rock and roll" history', "What is the origin?"]


def test_conjunction_inside_brackets_is_ignored():
    result = decompose_question("What is the policy (terms and conditions) and when does it expire?")
    assert result.questions == [
        "What is the policy (terms and conditions)?",
        "When does it expire?",
    ]


def test_semicolon_splits_two_questions():
    result = decompose_question("What is the refund policy; how is the shipping time calculated?")
    assert result.questions == [
        "What is the refund policy?",
        "How is the shipping time calculated?",
    ]
    assert result.parts[1].split_on == "semicolon"


def test_min_words_blocks_fragment_splits():
    result = decompose_question("Is it open and when?", min_words=3)
    assert not result.is_compound


def test_single_question_is_returned_unchanged_with_question_mark():
    result = decompose_question("What is the refund window?")
    assert result.questions == ["What is the refund window?"]
    assert result.parts[0].split_on is None


def test_pronouns_mark_sub_questions_as_context_dependent():
    result = decompose_question("What is the policy? When does it expire?")
    assert [part.depends_on_context for part in result.parts] == [False, True]


def test_duplicate_sub_questions_are_removed_ignoring_case():
    result = decompose_question("What is RAG? what is rag?")
    assert result.questions == ["What is RAG?"]


def test_max_parts_caps_output_and_sets_truncated_flag():
    result = decompose_question("What is A? What is B? What is C?", max_parts=2)
    assert len(result.parts) == 2
    assert result.truncated is True


def test_decomposition_indices_are_sequential():
    result = decompose_question("What is A? Who is B? When is C?")
    assert [part.index for part in result.parts] == [0, 1, 2]


@pytest.mark.parametrize("bad", ["", "   "])
def test_decompose_rejects_blank_input(bad):
    with pytest.raises(ValueError):
        decompose_question(bad)


def test_decompose_rejects_invalid_limits():
    with pytest.raises(ValueError):
        decompose_question("What is it?", min_words=0)
    with pytest.raises(ValueError):
        decompose_question("What is it?", max_parts=0)


# ---------------------------------------------------------------------------
# Multi-query expansion
# ---------------------------------------------------------------------------


def test_expansion_starts_with_original_and_adds_synonyms():
    variants = expand_query("refund policy")
    assert variants[0] == "refund policy"
    assert "refund rule" in variants
    assert "refund guideline" in variants


def test_expansion_is_capped_and_deduplicated():
    variants = expand_query("refund policy", ExpansionConfig(max_queries=2))
    assert len(variants) == 2
    assert variants[0] == "refund policy"


def test_expansion_deduplicates_variants_that_match_the_original():
    config = ExpansionConfig(synonyms={"fast": ("Fast", "quick")}, include_term_variants=False)
    assert expand_query("Fast delivery", config) == ["Fast delivery", "quick delivery"]


def test_expansion_adds_abbreviation_forms_in_both_directions():
    config = ExpansionConfig(synonyms={}, include_term_variants=False)
    forward = expand_query("kpi dashboard", config)
    assert "key performance indicator dashboard" in forward
    reverse = expand_query("key performance indicator dashboard", config)
    assert "kpi dashboard" in reverse


def test_expansion_can_disable_term_variants_and_synonyms():
    config = ExpansionConfig(synonyms={}, include_term_variants=False, include_abbreviation_forms=False)
    assert expand_query("refund policy", config) == ["refund policy"]


def test_term_variants_cover_plurals_and_singulars():
    assert term_variants("policy") == ["policies"]
    assert term_variants("policies") == ["policy"]
    assert term_variants("box") == ["boxes"]
    assert term_variants("cities") == ["city"]
    assert term_variants("boss") == ["bosses"]
    assert term_variants("the") == []
    assert term_variants("is") == []


def test_plural_and_singular_helpers():
    assert plural_of("day") == "days"
    assert plural_of("church") == "churches"
    assert plural_of("city") == "cities"
    assert singular_of("glasses") == "glass"
    assert singular_of("refund") is None
    assert singular_of("class") is None


def test_expansion_lowercases_generated_variants_but_not_the_original():
    variants = expand_query("Refund Policy")
    assert variants[0] == "Refund Policy"
    assert all(variant == variant.lower() for variant in variants[1:])


def test_expansion_rejects_blank_and_invalid_config():
    with pytest.raises(ValueError):
        expand_query("   ")
    with pytest.raises(ValueError):
        ExpansionConfig(max_queries=0)
    with pytest.raises(ValueError):
        ExpansionConfig(max_synonyms_per_term=-1)


# ---------------------------------------------------------------------------
# Reciprocal rank fusion
# ---------------------------------------------------------------------------


def test_rrf_scores_follow_the_reciprocal_rank_formula():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [result.key for result in fused] == ["b", "a", "c"]
    by_key = {result.key: result for result in fused}
    assert by_key["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert by_key["a"].score == pytest.approx(1 / 61)
    assert by_key["b"].ranks == {0: 2, 1: 1}


def test_rrf_ties_are_broken_by_key_regardless_of_list_order():
    forward = reciprocal_rank_fusion([["a"], ["b"]])
    backward = reciprocal_rank_fusion([["b"], ["a"]])
    assert [r.key for r in forward] == ["a", "b"]
    assert [r.key for r in backward] == ["a", "b"]


def test_rrf_tie_on_score_prefers_item_supported_by_more_lists():
    fused = reciprocal_rank_fusion(
        [["x"], ["x"], ["y"]],
        weights=[1.0, 0.0, 1.0],
    )
    assert [result.key for result in fused] == ["x", "y"]
    assert fused[0].support == 2
    assert fused[1].support == 1


def test_rrf_repeated_item_within_a_list_counts_only_once():
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    by_key = {result.key: result for result in fused}
    assert by_key["a"].score == pytest.approx(1 / 61)
    assert by_key["b"].ranks == {0: 2}


def test_rrf_smaller_k_gives_top_ranks_more_weight():
    lists = [["a", "b"], ["b", "a"], ["b", "c"]]
    sharp = reciprocal_rank_fusion(lists, k=1)
    assert sharp[0].key == "b"
    smooth = reciprocal_rank_fusion(lists, k=1000)
    assert smooth[0].score < sharp[0].score


def test_rrf_weights_scale_contributions():
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[3.0, 1.0])
    assert [result.key for result in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(3 / 61, rel=1e-9)


def test_rrf_key_function_fuses_dict_items_and_keeps_first_occurrence():
    docs_bm25 = [{"id": "d1", "text": "one"}, {"id": "d2", "text": "two"}]
    docs_vector = [{"id": "d2", "text": "two v"}, {"id": "d3", "text": "three"}]
    fused = reciprocal_rank_fusion([docs_bm25, docs_vector], key=lambda doc: doc["id"])
    assert fused[0].key == "d2"
    assert fused[0].item["text"] == "two"
    assert {result.key for result in fused} == {"d1", "d2", "d3"}


def test_rrf_top_n_truncates_output():
    fused = reciprocal_rank_fusion([["a", "b", "c"]], top_n=2)
    assert [result.key for result in fused] == ["a", "b"]


def test_rrf_validates_arguments():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[-1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], top_n=-1)


def test_rrf_requires_hashable_items_or_a_key_function():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion([[{"id": 1}]])


def test_rrf_empty_input_returns_empty_list():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# ---------------------------------------------------------------------------
# Query planning
# ---------------------------------------------------------------------------

from query.plan import build_query_plan  # noqa: E402


def test_compound_question_produces_one_sub_plan_per_part_with_its_own_intent():
    plan = build_query_plan("What is the refund window and how do I request one?")
    assert plan.is_compound
    assert [sub.text for sub in plan.sub_queries] == [
        "What is the refund window?",
        "How do I request one?",
    ]
    assert [sub.intent.intent for sub in plan.sub_queries] == [Intent.FACTOID, Intent.PROCEDURE]
    assert any("split into 2" in note for note in plan.notes)


def test_single_question_reuses_the_whole_question_intent():
    plan = build_query_plan("Summarize the quarterly report")
    assert not plan.is_compound
    assert plan.intent.intent is Intent.SUMMARY
    assert plan.sub_queries[0].intent is plan.intent
    assert plan.notes == ()


def test_plan_normalizes_with_the_vocabulary_and_keeps_original_text():
    plan = build_query_plan("refnud policy", vocabulary=Vocabulary(["refund", "policy"]))
    assert plan.original == "refnud policy"
    assert plan.normalized.text == "refund policy"
    assert plan.normalized.corrections[0].corrected == "refund"


def test_plan_notes_pronoun_dependence_for_single_questions():
    plan = build_query_plan("What does it cost?")
    assert any("pronoun" in note for note in plan.notes)


def test_retrieval_queries_are_unique_ordered_and_limited():
    plan = build_query_plan("What is the refund window and how do I request one?")
    queries = plan.retrieval_queries()
    assert queries[0] == "What is the refund window?"
    assert len({tuple(q.lower().split()) for q in queries}) == len(queries)
    assert plan.retrieval_queries(limit=3) == queries[:3]
    with pytest.raises(ValueError):
        plan.retrieval_queries(limit=0)


def test_plan_rejects_blank_question():
    with pytest.raises(ValueError):
        build_query_plan("  ")


def test_plan_records_truncation_when_parts_exceed_the_cap():
    plan = build_query_plan("What is A? What is B? What is C?", max_parts=2)
    assert plan.truncated
    assert len(plan.sub_queries) == 2
    assert any("truncated" in note for note in plan.notes)


def test_term_variants_skip_verbs_after_auxiliaries_and_the_leading_word():
    # "request" follows "I" and "one" is a stopword, so no variant is produced at all.
    assert expand_query("How do I request one?") == ["How do I request one?"]
    # "Summarize" leads the query, so only the noun "report" gets a plural variant.
    assert expand_query("Summarize the report") == ["Summarize the report", "summarize the reports"]
    assert "refund policies" in expand_query("refund policy")
