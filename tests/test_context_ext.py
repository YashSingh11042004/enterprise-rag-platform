"""Tests for the context package: token estimation, similarity, near-duplicate removal,
budgeted MMR packing and citation handling. Everything runs offline."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from context.citations import (  # noqa: E402
    CitationIndex,
    SourceRef,
    cited_numbers,
    format_markers,
    parse_citation_markers,
    strip_citation_markers,
    with_source_list,
)
from context.dedupe import dedupe_chunks, jaccard, shingles  # noqa: E402
from context.packer import (  # noqa: E402
    REASON_EMPTY,
    REASON_MAX_CHUNKS,
    REASON_MIN_SCORE,
    REASON_OVER_BUDGET,
    REASON_REDUNDANT,
    pack_context,
)
from context.similarity import cosine_similarity, term_counts, words  # noqa: E402
from context.tokens import estimate_tokens, is_code_like, truncate_to_budget  # noqa: E402


def make_chunk(chunk_id, text, score=None, source="doc.pdf", page=1):
    chunk = {"id": chunk_id, "text": text, "source": source, "page": page}
    if score is not None:
        chunk["score"] = score
    return chunk


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


def test_empty_text_costs_nothing():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n\t ") == 0


def test_prose_heuristic_counts_letters_digits_and_symbols():
    assert estimate_tokens("Hello world", mode="prose") == 4  # ceil(5/4) twice
    assert estimate_tokens("12345", mode="prose") == 2  # ceil(5/3)
    assert estimate_tokens("a+b", mode="prose") == 3  # letter, symbol, letter


def test_non_ascii_letters_cost_one_token_each():
    assert estimate_tokens("\u6570\u636e", mode="prose") == 2


def test_code_mode_splits_identifiers_at_camel_case_boundaries():
    identifier = "getUserNameFromDatabase"
    # get=1, User=2, Name=2, From=2, Database=3
    assert estimate_tokens(identifier, mode="code") == 10
    assert estimate_tokens(identifier, mode="prose") == 6


def test_code_mode_counts_indentation_runs():
    # x = 1, an eight-space indent = 2, y = 1
    assert estimate_tokens("x\n        y", mode="code") == 4
    assert estimate_tokens("x\n        y", mode="prose") == 2


def test_auto_mode_uses_code_heuristics_for_code_and_prose_for_text():
    code = "def add(a, b):\n    return a + b"
    prose = "The quick brown fox jumps over the lazy dog."
    assert is_code_like(code)
    assert not is_code_like(prose)
    assert estimate_tokens(code) == estimate_tokens(code, mode="code")
    assert estimate_tokens(prose) == estimate_tokens(prose, mode="prose")


def test_is_code_like_handles_empty_and_blank_text():
    assert not is_code_like("")
    assert not is_code_like("  \n  ")


def test_estimate_rejects_unknown_mode():
    with pytest.raises(ValueError):
        estimate_tokens("text", mode="markdown")


def test_estimate_is_additive_over_space_separated_pieces():
    left, right = "alpha beta gamma", "delta epsilon"
    assert estimate_tokens(f"{left} {right}", mode="prose") == estimate_tokens(
        left, mode="prose"
    ) + estimate_tokens(right, mode="prose")


def test_truncate_returns_longest_prefix_within_budget():
    text = "one two three four five six seven"
    cut = truncate_to_budget(text, 4, mode="prose")
    assert cut == "one two three"
    assert estimate_tokens(cut, mode="prose") <= 4


@pytest.mark.parametrize("budget", range(1, 12))
def test_truncate_never_exceeds_budget(budget):
    text = "Quarterly revenue grew while operating costs stayed flat across regions."
    cut = truncate_to_budget(text, budget, mode="prose")
    assert estimate_tokens(cut, mode="prose") <= budget
    assert text.startswith(cut)


def test_truncate_returns_text_unchanged_when_it_fits_and_empty_for_zero_budget():
    text = "short text"
    assert truncate_to_budget(text, 100) == text
    assert truncate_to_budget(text, 0) == ""
    with pytest.raises(ValueError):
        truncate_to_budget(text, -1)


def test_truncate_returns_empty_when_no_prefix_fits():
    assert truncate_to_budget("supercalifragilistic word", 1, mode="prose") == ""


# ---------------------------------------------------------------------------
# Term similarity
# ---------------------------------------------------------------------------


def test_words_lowercases_and_keeps_apostrophes():
    assert words("Hello, World! Don't stop.") == ["hello", "world", "don't", "stop"]


def test_term_counts_drop_stopwords_and_conflate_plurals():
    counts = term_counts("The policies and the policy")
    assert counts == {"policy": 2}
    kept_stopwords = term_counts("The policy", drop_stopwords=False)
    assert kept_stopwords["the"] == 1


def test_cosine_similarity_basic_values():
    assert cosine_similarity({"a": 1.0}, {"a": 1.0}) == pytest.approx(1.0)
    assert cosine_similarity({"a": 1.0}, {"b": 1.0}) == 0.0
    assert cosine_similarity({"a": 1.0, "b": 1.0}, {"a": 1.0}) == pytest.approx(0.70710678, rel=1e-6)


def test_cosine_similarity_is_zero_for_empty_vectors():
    assert cosine_similarity({}, {"a": 1.0}) == 0.0
    assert cosine_similarity({"a": 0.0}, {"a": 1.0}) == 0.0


# ---------------------------------------------------------------------------
# Near-duplicate removal
# ---------------------------------------------------------------------------


def test_shingles_are_word_ngrams():
    assert shingles("a b c d", 2) == frozenset({("a", "b"), ("b", "c"), ("c", "d")})
    assert shingles("Short", 3) == frozenset({("short",)})
    assert shingles("...", 3) == frozenset()
    with pytest.raises(ValueError):
        shingles("text", 0)


def test_jaccard_edge_cases():
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0
    assert jaccard(set(), {1}) == 0.0
    assert jaccard({1}, {1}) == 1.0


def test_exact_duplicate_is_removed_and_reported():
    chunks = [make_chunk("a", "The refund window is fourteen days from delivery."),
              make_chunk("b", "The refund window is fourteen days from delivery.")]
    result = dedupe_chunks(chunks, threshold=0.8)
    assert [chunk["id"] for chunk in result.kept] == ["a"]
    assert result.removed_count == 1
    record = result.duplicates[0]
    assert (record.removed_id, record.kept_id) == ("b", "a")
    assert record.similarity == 1.0


BASE = "the quick brown fox jumps over the lazy dog today"
VARIANT = BASE + " again"  # 8 shared trigrams out of 9 distinct ones: similarity 8/9


@pytest.mark.parametrize(
    "threshold, expected_removed",
    [(0.8, 1), (8 / 9, 1), (0.9, 0), (1.0, 0)],
)
def test_threshold_decides_near_duplicates(threshold, expected_removed):
    chunks = [make_chunk("base", BASE), make_chunk("variant", VARIANT)]
    result = dedupe_chunks(chunks, threshold=threshold, ngram=3)
    assert result.removed_count == expected_removed


def test_similarity_at_exact_threshold_counts_as_duplicate():
    chunks = [make_chunk("base", BASE), make_chunk("variant", VARIANT)]
    result = dedupe_chunks(chunks, threshold=8 / 9)
    assert result.duplicates[0].similarity == pytest.approx(0.8889, abs=1e-4)


def test_distinct_chunks_are_all_kept():
    chunks = [
        make_chunk("a", "Refunds are processed within fourteen days."),
        make_chunk("b", "Shipping to Europe takes five business days."),
        make_chunk("c", "The office kitchen rota changes every Monday."),
    ]
    result = dedupe_chunks(chunks, threshold=0.5)
    assert result.removed_count == 0
    assert [c["id"] for c in result.kept] == ["a", "b", "c"]


def test_chunks_without_words_are_never_duplicates():
    chunks = [make_chunk("a", "..."), make_chunk("b", "!!!")]
    result = dedupe_chunks(chunks, threshold=0.1)
    assert result.removed_count == 0
    assert len(result.kept) == 2


def test_first_occurrence_is_kept_in_input_order():
    chunks = [
        make_chunk("first", "alpha beta gamma delta epsilon"),
        make_chunk("second", "alpha beta gamma delta epsilon zeta"),
        make_chunk("third", "alpha beta gamma delta epsilon"),
    ]
    result = dedupe_chunks(chunks, threshold=0.7)
    assert [c["id"] for c in result.kept] == ["first"]
    assert {d.removed_id for d in result.duplicates} == {"second", "third"}


def test_chunks_without_ids_get_positional_ids():
    chunks = [{"text": "same words here for testing"}, {"text": "same words here for testing"}]
    result = dedupe_chunks(chunks)
    assert result.duplicates[0].removed_id == "#1"
    assert result.duplicates[0].kept_id == "#0"


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5])
def test_dedupe_rejects_threshold_outside_unit_interval(bad):
    with pytest.raises(ValueError):
        dedupe_chunks([], threshold=bad)


# ---------------------------------------------------------------------------
# Budgeted packing with MMR
# ---------------------------------------------------------------------------


def _many_chunks(count):
    return [
        make_chunk(f"c{i}", f"Topic{i} covers unique subject{i} details alpha{i} beta{i}", score=1.0 - i * 0.01)
        for i in range(count)
    ]


def test_packing_never_exceeds_token_budget():
    packed = pack_context(_many_chunks(10), token_budget=80)
    assert packed.tokens_used <= 80
    assert 0 < packed.selected_count < 10
    assert packed.token_budget == 80


def test_over_budget_chunks_are_reported_with_the_tokens_needed():
    packed = pack_context(_many_chunks(10), token_budget=80)
    over = [item for item in packed.dropped if item.reason == REASON_OVER_BUDGET]
    assert over
    assert all("tokens" in item.detail for item in over)


def test_oversized_single_chunk_is_dropped_and_context_is_empty():
    huge = make_chunk("huge", " ".join(f"word{i}" for i in range(200)))
    packed = pack_context([huge], token_budget=20)
    assert packed.text == ""
    assert packed.tokens_used == 0
    assert packed.dropped[0].reason == REASON_OVER_BUDGET


def test_min_score_drops_weak_chunks_with_reason():
    chunks = [make_chunk("strong", "Refund policy details", score=0.9),
              make_chunk("weak", "Office kitchen rota", score=0.2)]
    packed = pack_context(chunks, token_budget=500, min_score=0.5)
    assert packed.chunk_ids == ("strong",)
    assert packed.dropped[0].chunk_id == "weak"
    assert packed.dropped[0].reason == REASON_MIN_SCORE
    assert "0.200" in packed.dropped[0].detail


def test_empty_text_is_dropped_with_reason():
    chunks = [make_chunk("blank", "   "), make_chunk("real", "Refund policy details")]
    packed = pack_context(chunks, token_budget=500)
    assert packed.chunk_ids == ("real",)
    assert len(packed.dropped) == 1
    assert packed.dropped[0].reason == REASON_EMPTY


def test_max_chunks_limits_selection_and_reports_the_rest():
    packed = pack_context(_many_chunks(5), token_budget=10_000, max_chunks=2, mmr=False)
    assert packed.selected_count == 2
    assert packed.dropped_by_reason() == {REASON_MAX_CHUNKS: 3}


def test_redundant_chunks_are_dropped_when_similarity_reaches_threshold():
    chunks = [
        make_chunk("a", "Refund policy allows returns within fourteen days.", score=0.9),
        make_chunk("copy", "Refund policy allows returns within fourteen days.", score=0.8),
        make_chunk("other", "Shipping to Europe takes five business days.", score=0.4),
    ]
    packed = pack_context(chunks, token_budget=10_000, redundancy_threshold=0.92, mmr=False)
    assert packed.chunk_ids == ("a", "other")
    assert packed.dropped[0].reason == REASON_REDUNDANT
    assert "similarity" in packed.dropped[0].detail


def test_mmr_prefers_a_diverse_chunk_over_a_near_relevant_overlap():
    chunks = [
        make_chunk("a", "Refund policy allows returns within fourteen days of purchase.", score=0.95),
        make_chunk("a2", "Refund policy allows returns within fourteen days after purchase, approvals needed.",
                   score=0.94),
        make_chunk("b", "Shipping to Europe takes five business days via express couriers.", score=0.7),
        make_chunk("c", "Office kitchen rota for the week of March.", score=0.1),
    ]
    diverse = pack_context(chunks, token_budget=10_000, max_chunks=2, mmr=True, mmr_lambda=0.5)
    assert diverse.chunk_ids == ("a", "b")
    relevance_only = pack_context(chunks, token_budget=10_000, max_chunks=2, mmr=False)
    assert relevance_only.chunk_ids == ("a", "a2")


def test_mmr_with_lambda_one_matches_relevance_order():
    chunks = _many_chunks(4)
    packed = pack_context(chunks, token_budget=10_000, mmr_lambda=1.0, redundancy_threshold=1.0)
    assert packed.chunk_ids == tuple(c["id"] for c in chunks)


def test_context_text_follows_rank_order_and_numbers_match_citation_index():
    chunks = [
        make_chunk("c1", "Refund policy allows returns within fourteen days.", score=0.9, source="policy.pdf", page=3),
        make_chunk("c2", "Shipping to Europe takes five business days.", score=0.6, source="shipping.pdf", page=1),
    ]
    packed = pack_context(chunks, token_budget=500, mmr=False)
    assert packed.numbers == {"c1": 1, "c2": 2}
    assert packed.text.startswith("[Source 1: policy.pdf, page 3]\nRefund policy")
    assert "[Source 2: shipping.pdf, page 1]" in packed.text
    index = CitationIndex.from_chunks([chunks[0], chunks[1]])
    assert index.number_for("c1") == packed.numbers["c1"]
    assert index.number_for("c2") == packed.numbers["c2"]


def test_header_omits_page_when_missing():
    packed = pack_context([make_chunk("x", "Some useful text here", source="notes.txt", page=None)], token_budget=200)
    assert packed.text.startswith("[Source 1: notes.txt]")


def test_missing_scores_fall_back_to_rank_order():
    chunks = [{"id": "first", "text": "Refund policy details here"},
              {"id": "second", "text": "Shipping to Europe takes days"}]
    packed = pack_context(chunks, token_budget=500, mmr=False, max_chunks=1)
    assert packed.chunk_ids == ("first",)


def test_empty_input_produces_empty_context():
    packed = pack_context([], token_budget=50)
    assert packed.text == ""
    assert packed.chunk_ids == ()
    assert packed.tokens_used == 0
    assert packed.dropped == ()


def test_duplicate_chunk_ids_are_rejected():
    with pytest.raises(ValueError):
        pack_context([make_chunk("same", "one"), make_chunk("same", "two")], token_budget=100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"token_budget": 0},
        {"token_budget": 10, "mmr_lambda": 1.5},
        {"token_budget": 10, "redundancy_threshold": 0.0},
        {"token_budget": 10, "max_chunks": 0},
    ],
)
def test_packer_validates_parameters(kwargs):
    with pytest.raises(ValueError):
        pack_context([make_chunk("a", "text")], **kwargs)


def test_custom_estimator_is_used_for_budget_accounting():
    chunks = [make_chunk("a", "x" * 40, score=0.9), make_chunk("b", "y" * 40, score=0.8)]
    # Each block is a 28-character header plus 40 characters, and the separator is 7 characters:
    # one block costs 75, so a 140 budget fits exactly one of the two.
    packed = pack_context(chunks, token_budget=140, estimator=len, redundancy_threshold=1.0)
    assert packed.tokens_used == 68
    assert packed.tokens_used <= 140
    assert packed.selected_count == 1
    assert packed.dropped[0].reason == REASON_OVER_BUDGET


def test_dropped_by_reason_counts_are_sorted_and_complete():
    chunks = [make_chunk("blank", ""), make_chunk("low", "Office rota text", score=0.1),
              make_chunk("keep", "Refund policy details", score=0.9)]
    packed = pack_context(chunks, token_budget=500, min_score=0.5)
    assert packed.dropped_by_reason() == {REASON_EMPTY: 1, REASON_MIN_SCORE: 1}


# ---------------------------------------------------------------------------
# Citation markers
# ---------------------------------------------------------------------------


def test_single_list_and_range_markers_are_expanded():
    assert parse_citation_markers("fact [1]")[0].numbers == (1,)
    assert parse_citation_markers("fact [1, 3]")[0].numbers == (1, 3)
    assert parse_citation_markers("fact [2-4]")[0].numbers == (2, 3, 4)
    assert parse_citation_markers("fact [1,2-3]")[0].numbers == (1, 2, 3)


def test_adjacent_markers_are_parsed_separately():
    markers = parse_citation_markers("A [1][2] B")
    assert [m.numbers for m in markers] == [(1,), (2,)]


def test_marker_positions_point_at_the_raw_text():
    text = "A [1] B"
    marker = parse_citation_markers(text)[0]
    assert text[marker.start : marker.end] == "[1]" == marker.raw


def test_zero_index_is_reported_as_an_issue_and_contributes_no_number():
    marker = parse_citation_markers("claim [0]")[0]
    assert marker.numbers == ()
    assert marker.issues == ("zero_index",)
    assert not marker.is_well_formed


def test_descending_and_oversized_ranges_are_reported():
    descending = parse_citation_markers("x [4-2]")[0]
    assert descending.issues == ("descending_range",)
    assert descending.numbers == ()
    oversized = parse_citation_markers("x [1-99]")[0]
    assert oversized.issues == ("range_too_large",)
    assert oversized.numbers == ()


def test_malformed_range_is_reported():
    marker = parse_citation_markers("x [1-2-3]")[0]
    assert marker.issues == ("malformed_range",)


def test_code_subscripts_are_not_mistaken_for_citations():
    assert parse_citation_markers("use rows[0] and data[12]") == []


def test_cited_numbers_ignore_malformed_markers():
    assert cited_numbers("A [1] and [0] and [3] and [5-2]") == (1, 3)


def test_strip_markers_removes_them_and_tidies_spacing():
    assert strip_citation_markers("Revenue grew [1] , costs fell [2].") == "Revenue grew, costs fell."


def test_format_markers_sorts_and_merges_duplicates():
    assert format_markers([3, 1, 3]) == "[1][3]"
    with pytest.raises(ValueError):
        format_markers([0])


def test_citation_index_numbers_chunks_in_order():
    chunks = [
        make_chunk("a", "text a", source="policy.pdf", page=2),
        make_chunk("b", "text b", source="faq.md", page=None),
    ]
    index = CitationIndex.from_chunks(chunks)
    assert len(index) == 2
    assert index.marker("a") == "[1]"
    assert index.marker("b") == "[2]"
    assert "b" in index
    assert index.get(2) == SourceRef(number=2, chunk_id="b", source="faq.md", page=None)
    assert index.get(3) is None


def test_citation_index_unknown_chunk_raises_key_error():
    index = CitationIndex.from_chunks([make_chunk("a", "text")])
    with pytest.raises(KeyError):
        index.number_for("missing")


def test_resolve_keeps_citation_order_and_skips_nonexistent_sources():
    index = CitationIndex.from_chunks([make_chunk("a", "one"), make_chunk("b", "two")])
    resolved = index.resolve("First [2], then [9] and [1] and [2].")
    assert [ref.chunk_id for ref in resolved] == ["b", "a"]


def test_citation_index_rejects_duplicate_numbers_and_ids():
    ref_a = SourceRef(number=1, chunk_id="a", source="x")
    ref_dup_number = SourceRef(number=1, chunk_id="b", source="y")
    with pytest.raises(ValueError):
        CitationIndex([ref_a, ref_dup_number])
    with pytest.raises(ValueError):
        CitationIndex([ref_a, SourceRef(number=2, chunk_id="a", source="y")])
    with pytest.raises(ValueError):
        CitationIndex([SourceRef(number=0, chunk_id="z", source="x")])


def test_source_list_rendering_and_appending():
    index = CitationIndex.from_chunks([
        make_chunk("a", "one", source="policy.pdf", page=2),
        make_chunk("b", "two", source="faq.md", page=None),
    ])
    assert index.render_source_list() == "[1] policy.pdf, page 2\n[2] faq.md"
    assert with_source_list("Answer [1].", index).endswith("Sources:\n[1] policy.pdf, page 2\n[2] faq.md")
    empty = CitationIndex([])
    assert with_source_list("Answer.", empty) == "Answer."


# ---------------------------------------------------------------------------
# Merging adjacent chunks
# ---------------------------------------------------------------------------

from context.budget import ContextBudget, per_question_budgets, split_budget  # noqa: E402
from context.merge import merge_adjacent_chunks, remove_overlap  # noqa: E402


def test_remove_overlap_drops_repeated_words_at_the_join():
    assert remove_overlap("alpha beta gamma", "beta gamma delta") == "delta"
    assert remove_overlap("alpha beta", "gamma delta") == "gamma delta"
    assert remove_overlap("same words", "same words") == ""


def test_consecutive_pages_of_one_document_are_merged_with_overlap_removed():
    chunks = [
        {"id": "a", "text": "Refunds are issued within fourteen days of delivery and", "source": "p.pdf", "page": 1, "score": 0.5},
        {"id": "b", "text": "days of delivery and must include the receipt.", "source": "p.pdf", "page": 2, "score": 0.9},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert len(merged) == 1
    assert merged[0]["text"] == (
        "Refunds are issued within fourteen days of delivery and must include the receipt."
    )
    assert merged[0]["merged_ids"] == ("a", "b")
    assert merged[0]["score"] == 0.9
    assert merged[0]["page"] == 1


def test_chunks_from_different_sources_are_never_merged():
    chunks = [
        {"id": "a", "text": "First", "source": "one.pdf", "page": 1},
        {"id": "b", "text": "Second", "source": "two.pdf", "page": 2},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert [item["merged_ids"] for item in merged] == [("a",), ("b",)]


def test_pages_beyond_the_gap_are_not_merged():
    chunks = [
        {"id": "a", "text": "Alpha", "source": "p.pdf", "page": 1},
        {"id": "b", "text": "Beta", "source": "p.pdf", "page": 4},
    ]
    assert len(merge_adjacent_chunks(chunks, max_gap=1)) == 2
    assert len(merge_adjacent_chunks(chunks, max_gap=3)) == 1


def test_merging_uses_document_order_even_when_ranking_order_differs():
    chunks = [
        {"id": "later", "text": "Second part", "source": "p.pdf", "page": 2, "score": 0.9},
        {"id": "earlier", "text": "First part", "source": "p.pdf", "page": 1, "score": 0.4},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert len(merged) == 1
    assert merged[0]["text"] == "First part\nSecond part"
    assert merged[0]["merged_ids"] == ("earlier", "later")
    assert merged[0]["id"] == "later"


def test_order_key_is_used_when_pages_are_missing():
    chunks = [
        {"id": "a", "text": "Step one", "source": "guide.md", "chunk_index": 3},
        {"id": "b", "text": "Step two", "source": "guide.md", "chunk_index": 4},
        {"id": "c", "text": "Step five", "source": "guide.md", "chunk_index": 7},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert [item["merged_ids"] for item in merged] == [("a", "b"), ("c",)]


def test_equal_order_positions_are_not_merged_without_pages():
    chunks = [
        {"id": "a", "text": "One", "source": "g.md", "chunk_index": 1},
        {"id": "b", "text": "Two", "source": "g.md", "chunk_index": 1},
    ]
    assert len(merge_adjacent_chunks(chunks)) == 2


def test_chunks_without_positions_stay_separate_and_keep_input_order():
    chunks = [
        {"id": "x", "text": "Loose note", "source": "n.txt"},
        {"id": "y", "text": "Another loose note", "source": "n.txt"},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert [item["id"] for item in merged] == ["x", "y"]


def test_output_order_follows_first_input_appearance():
    chunks = [
        {"id": "b", "text": "B text", "source": "x.pdf", "page": 5, "score": 0.9},
        {"id": "a", "text": "A text", "source": "y.pdf", "page": 1, "score": 0.8},
        {"id": "c", "text": "C text", "source": "x.pdf", "page": 6, "score": 0.7},
    ]
    merged = merge_adjacent_chunks(chunks)
    assert [item["id"] for item in merged] == ["b", "a"]
    assert merged[0]["merged_ids"] == ("b", "c")


def test_merge_rejects_negative_gap():
    with pytest.raises(ValueError):
        merge_adjacent_chunks([], max_gap=-1)


# ---------------------------------------------------------------------------
# Budget splitting
# ---------------------------------------------------------------------------


def test_split_budget_always_sums_to_the_available_tokens():
    for available in (0, 1, 7, 100, 1001):
        shares = split_budget([1, 2, 3], available)
        assert sum(shares) == available
        assert all(share >= 0 for share in shares)


def test_split_budget_is_proportional_with_largest_remainder_rounding():
    assert split_budget([1, 1, 2], 10) == [3, 2, 5]


def test_split_budget_honours_minimum_share_when_it_fits():
    shares = split_budget([1, 2, 3], 100, minimum=10)
    assert shares == [22, 33, 45]
    assert all(share >= 10 for share in shares)


def test_split_budget_drops_minimum_when_it_cannot_fit():
    assert split_budget([5, 5], 3, minimum=2) == [2, 1]


def test_split_budget_shares_equally_when_all_weights_are_zero():
    assert split_budget([0, 0], 7) == [4, 3]


def test_split_budget_handles_empty_and_rejects_invalid_input():
    assert split_budget([], 10) == []
    with pytest.raises(ValueError):
        split_budget([1], -1)
    with pytest.raises(ValueError):
        split_budget([1], 10, minimum=-1)
    with pytest.raises(ValueError):
        split_budget([-1, 2], 10)


def test_context_budget_subtracts_reservations():
    budget = ContextBudget(total_tokens=4096, reserved_for_answer=1024, reserved_for_prompt=512)
    assert budget.available == 2560


def test_context_budget_reserves_more_for_a_long_question():
    budget = ContextBudget(total_tokens=2000, reserved_for_answer=500, reserved_for_prompt=200)
    longer = budget.reserve_for_question("Explain the refund policy in detail for enterprise customers.")
    assert longer.available < budget.available


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_tokens": 0},
        {"total_tokens": 100, "reserved_for_answer": -1},
        {"total_tokens": 100, "reserved_for_answer": 90, "reserved_for_prompt": 20},
    ],
)
def test_context_budget_validates_arguments(kwargs):
    with pytest.raises(ValueError):
        ContextBudget(**kwargs)


def test_per_question_budgets_weight_longer_questions_more_and_sum_to_available():
    budget = ContextBudget(total_tokens=2000, reserved_for_answer=500, reserved_for_prompt=200)
    shares = per_question_budgets(["What is it?", "Explain the refund policy in detail please."], budget, minimum=50)
    assert sum(shares) == budget.available
    assert shares[1] > shares[0]
    assert all(share >= 50 for share in shares)
