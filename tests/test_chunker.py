"""Unit tests for the chunker (pure Python, no ML dependencies)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ingestion.chunker import chunk_fixed, chunk_paragraph, chunk_sentence, chunk_text

PAGE = {"page": 1, "source": "doc.pdf"}


def pages(n_words):
    return [{**PAGE, "text": " ".join(f"w{i}" for i in range(n_words))}]


def test_fixed_chunks_respect_size_and_metadata():
    chunks = chunk_fixed(pages(120), chunk_size=50, overlap=10, min_words=5)
    assert chunks and all(c["word_count"] <= 50 for c in chunks)
    assert all(c["page"] == 1 and c["source"] == "doc.pdf" for c in chunks)
    assert chunks[0]["chunk_strategy"] == "fixed"


def test_fixed_overlap_repeats_words():
    chunks = chunk_fixed(pages(100), chunk_size=40, overlap=10, min_words=5)
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-10:] == second[:10]


def test_fixed_drops_chunks_below_min_words():
    assert chunk_fixed(pages(5), chunk_size=50, overlap=0, min_words=20) == []


def test_sentence_chunking_returns_chunks():
    text = " ".join(f"This is sentence number {i} with enough words." for i in range(12))
    chunks = chunk_sentence([{**PAGE, "text": text}], sentences_per_chunk=4,
                            overlap_sentences=1, min_words=5)
    assert len(chunks) >= 3


def para_pages(*paragraphs):
    return [{**PAGE, "text": "\n\n".join(paragraphs)}]


def test_paragraph_splits_on_blank_lines():
    chunks = chunk_paragraph(para_pages(
        "The first paragraph has enough words.",
        "The second paragraph also has enough words.",
        "The third paragraph is here with words too.",
    ), min_words=5)
    assert [c["text"] for c in chunks] == [
        "The first paragraph has enough words.",
        "The second paragraph also has enough words.",
        "The third paragraph is here with words too.",
    ]
    assert [c["word_count"] for c in chunks] == [6, 7, 8]
    assert all(c["chunk_strategy"] == "paragraph" for c in chunks)


def test_paragraph_keeps_single_newlines_inside_one_paragraph():
    text = "This paragraph wraps onto\na second line of the same paragraph."
    chunks = chunk_paragraph(para_pages(text), min_words=5)
    assert [c["text"] for c in chunks] == [text]


def test_paragraph_preserves_short_paragraphs_and_keeps_exact_minimum():
    paragraphs = ("Short opening.", "one two three four five", "Short ending.")
    chunks = chunk_paragraph(para_pages(*paragraphs), min_words=5)
    assert [c["text"] for c in chunks] == list(paragraphs)
    assert [c["word_count"] for c in chunks] == [2, 5, 2]
    assert all(c["page"] == 1 and c["source"] == "doc.pdf" for c in chunks)


def test_paragraph_at_max_words_is_kept_whole():
    text = " ".join(f"w{i}" for i in range(60))
    chunks = chunk_paragraph(para_pages(text), min_words=5, max_words=60)
    assert len(chunks) == 1
    assert chunks[0]["text"] == text
    assert chunks[0]["word_count"] == 60
    assert chunks[0]["chunk_strategy"] == "paragraph"


def test_oversized_paragraph_is_split_into_chunks_within_max_words():
    text = " ".join(f"w{i}" for i in range(150))
    chunks = chunk_paragraph(para_pages(text), min_words=5, max_words=60)
    assert len(chunks) > 1
    assert all(c["word_count"] <= 60 for c in chunks)
    assert all(c["page"] == 1 and c["source"] == "doc.pdf" for c in chunks)
    assert chunks[0]["text"].split()[0] == "w0"
    assert chunks[-1]["text"].split()[-1] == "w149"


def test_paragraph_oversized_with_small_max_words_terminates():
    # Used to hang: the hardcoded overlap of 50 was not smaller than max_words=40.
    text = " ".join(f"w{i}" for i in range(60))
    chunks = chunk_paragraph(para_pages(text), min_words=5, max_words=40)
    assert chunks
    assert all(c["word_count"] <= 40 for c in chunks)
    assert chunks[-1]["text"].split()[-1] == "w59"


def test_paragraph_rejects_max_words_below_one():
    text = " ".join(f"w{i}" for i in range(30))
    with pytest.raises(ValueError, match="max_words must be at least 1"):
        chunk_paragraph(para_pages(text), min_words=5, max_words=0)


def test_fixed_rejects_overlap_not_smaller_than_chunk_size():
    # Used to hang forever; the window never advanced.
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_fixed(pages(200), chunk_size=50, overlap=50, min_words=1)
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_fixed(pages(200), chunk_size=50, overlap=60, min_words=1)


def test_sentence_rejects_overlap_not_smaller_than_window():
    # Used to hang forever; the window never advanced.
    text = " ".join(f"This is sentence {i}." for i in range(30))
    with pytest.raises(ValueError, match="smaller than sentences_per_chunk"):
        chunk_sentence([{**PAGE, "text": text}], sentences_per_chunk=3,
                       overlap_sentences=3, min_words=1)


def test_chunk_text_defaults_to_fixed_strategy():
    text_pages = pages(120)
    expected = chunk_fixed(text_pages, chunk_size=50, overlap=10, min_words=5)
    assert expected
    assert chunk_text(text_pages, chunk_size=50, overlap=10, min_words=5) == expected


def test_chunk_text_routes_fixed_strategy():
    text_pages = pages(120)
    expected = chunk_fixed(text_pages, chunk_size=50, overlap=10, min_words=5)
    chunks = chunk_text(text_pages, strategy="fixed", chunk_size=50, overlap=10, min_words=5)
    assert chunks == expected
    assert all(c["chunk_strategy"] == "fixed" for c in chunks)


def test_chunk_text_routes_sentence_strategy():
    text = " ".join(f"This is sentence number {i} with enough words." for i in range(12))
    text_pages = [{**PAGE, "text": text}]
    expected = chunk_sentence(text_pages, min_words=5)
    assert expected
    chunks = chunk_text(text_pages, strategy="sentence", min_words=5)
    assert chunks == expected
    assert all(c["chunk_strategy"] == "sentence" for c in chunks)


def test_chunk_text_routes_paragraph_strategy():
    text_pages = para_pages(
        "The first paragraph has enough words.",
        "The second paragraph also has enough words.",
    )
    expected = chunk_paragraph(text_pages, min_words=5)
    assert expected
    chunks = chunk_text(text_pages, strategy="paragraph", min_words=5)
    assert chunks == expected
    assert all(c["chunk_strategy"] == "paragraph" for c in chunks)
