"""Unit tests for the chunker (pure Python, no ML dependencies)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ingestion.chunker import chunk_fixed, chunk_sentence, chunk_text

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


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="bogus"):
        chunk_text(pages(100), strategy="bogus", min_words=1)
