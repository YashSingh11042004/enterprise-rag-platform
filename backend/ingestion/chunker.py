"""Advanced text chunking with multiple strategies."""
from typing import Any


def chunk_fixed(
    pages: list[dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 50,
    min_words: int = 20,
) -> list[dict[str, Any]]:
    """Fixed-size word-count chunking with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    chunks = []
    for page_data in pages:
        words = page_data["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            if len(chunk_words) >= min_words:
                chunks.append({
                    "text": " ".join(chunk_words),
                    "page": page_data["page"],
                    "source": page_data["source"],
                    "chunk_strategy": "fixed",
                    "word_count": len(chunk_words),
                })
            if end == len(words):
                break
            start += chunk_size - overlap
    return chunks


def chunk_sentence(
    pages: list[dict[str, Any]],
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
    min_words: int = 20,
) -> list[dict[str, Any]]:
    """Sentence-boundary-aware chunking."""
    import re
    if sentences_per_chunk <= 0:
        raise ValueError("sentences_per_chunk must be positive")
    if not 0 <= overlap_sentences < sentences_per_chunk:
        raise ValueError("overlap_sentences must be non-negative and smaller than sentences_per_chunk")
    chunks = []
    for page_data in pages:
        sentences = re.split(r"(?<=[.!?])\s+", page_data["text"].strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        start = 0
        while start < len(sentences):
            end = min(start + sentences_per_chunk, len(sentences))
            group = sentences[start:end]
            text = " ".join(group)
            if len(text.split()) >= min_words:
                chunks.append({
                    "text": text,
                    "page": page_data["page"],
                    "source": page_data["source"],
                    "chunk_strategy": "sentence",
                    "word_count": len(text.split()),
                })
            if end == len(sentences):
                break
            start += sentences_per_chunk - overlap_sentences
    return chunks


def chunk_paragraph(
    pages: list[dict[str, Any]],
    min_words: int = 20,
    max_words: int = 600,
) -> list[dict[str, Any]]:
    """Paragraph-based chunking, splits oversized paragraphs."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    chunks = []
    for page_data in pages:
        paragraphs = [p.strip() for p in page_data["text"].split("\n\n") if p.strip()]
        for para in paragraphs:
            words = para.split()
            if len(words) < min_words:
                continue
            if len(words) <= max_words:
                chunks.append({
                    "text": para,
                    "page": page_data["page"],
                    "source": page_data["source"],
                    "chunk_strategy": "paragraph",
                    "word_count": len(words),
                })
            else:
                # Split oversized paragraph with fixed chunking
                sub_pages = [{"text": para, "page": page_data["page"], "source": page_data["source"]}]
                chunks.extend(chunk_fixed(
                    sub_pages, chunk_size=max_words, overlap=min(50, max_words - 1),
                    min_words=min_words,
                ))
    return chunks


def chunk_text(
    pages: list[dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 50,
    min_words: int = 20,
    strategy: str = "fixed",
) -> list[dict[str, Any]]:
    if strategy == "sentence":
        return chunk_sentence(pages, min_words=min_words)
    if strategy == "paragraph":
        return chunk_paragraph(pages, min_words=min_words)
    return chunk_fixed(pages, chunk_size=chunk_size, overlap=overlap, min_words=min_words)
