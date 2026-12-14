"""Unit tests for the chunker (pure Python, no ML dependencies)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ingestion.chunker import chunk_fixed, chunk_paragraph, chunk_sentence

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


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_fixed_window(size, overlap):
    with pytest.raises(ValueError):
        chunk_fixed([], chunk_size=size, overlap=overlap)


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_sentence_window(size, overlap):
    with pytest.raises(ValueError):
        chunk_sentence([], sentences_per_chunk=size, overlap_sentences=overlap)


@pytest.mark.parametrize("size", [0, -1])
def test_invalid_paragraph_window(size):
    with pytest.raises(ValueError):
        chunk_paragraph([], max_words=size)


def page(text):
    return [{"text": text, "page": 3, "source": "example.txt"}]


def test_fixed_overlap_and_metadata():
    chunks = chunk_fixed(page("a b c d e f g"), chunk_size=4, overlap=1, min_words=1)
    assert [c["text"] for c in chunks] == ["a b c d", "d e f g"]
    assert all(c["page"] == 3 and c["source"] == "example.txt" for c in chunks)
    assert all(c["word_count"] == 4 and c["chunk_strategy"] == "fixed" for c in chunks)


def test_sentence_overlap():
    chunks = chunk_sentence(page("One. Two. Three. Four."), 3, 1, min_words=1)
    assert [c["text"] for c in chunks] == ["One. Two. Three.", "Three. Four."]


@pytest.mark.parametrize("size", [1, 40, 50, 60])
def test_small_paragraph_window_preserves_words(size):
    words = [f"word{i}" for i in range(85)]
    chunks = chunk_paragraph(page(" ".join(words)), max_words=size, min_words=1)
    assert chunks and all(1 <= c["word_count"] <= size for c in chunks)
    assert set(" ".join(c["text"] for c in chunks).split()) == set(words)
    assert all(c["page"] == 3 and c["source"] == "example.txt" for c in chunks)
