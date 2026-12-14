"""Score-based reranking of retrieved chunks."""
import re
from typing import Any


_WORD_RE = re.compile(r"\b\w{3,}\b")


def rerank_by_keyword(
    query: str,
    chunks: list[dict[str, Any]],
    keyword_boost: float = 0.15,
) -> list[dict[str, Any]]:
    """Boost chunks that contain query keywords."""
    query_words = set(_WORD_RE.findall(query.lower()))
    if not query_words:
        return chunks

    ranked = []
    for chunk in chunks:
        chunk_words = set(_WORD_RE.findall(chunk["text"].lower()))
        matches = sum(1 for w in query_words if w in chunk_words)
        keyword_score = matches / max(len(query_words), 1)
        combined = chunk.get("score", 0.5) + keyword_score * keyword_boost
        ranked.append({**chunk, "score": round(min(combined, 1.0), 4), "keyword_matches": matches})

    return sorted(ranked, key=lambda x: x["score"], reverse=True)


def rerank_by_position(
    chunks: list[dict[str, Any]],
    position_weight: float = 0.05,
) -> list[dict[str, Any]]:
    """Slight boost to chunks from earlier pages (often more relevant for summaries)."""
    if not chunks:
        return chunks
    max_page = max((c.get("page") or 1) for c in chunks)
    ranked = []
    for chunk in chunks:
        page = chunk.get("page") or 1
        pos_boost = position_weight * (1 - (page - 1) / max(max_page, 1))
        combined = chunk.get("score", 0.5) + pos_boost
        ranked.append({**chunk, "score": round(min(combined, 1.0), 4)})
    return sorted(ranked, key=lambda x: x["score"], reverse=True)


def apply_reranking(
    query: str,
    chunks: list[dict[str, Any]],
    strategies: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not chunks:
        return chunks
    strategies = strategies or ["keyword"]
    result = list(chunks)
    if "keyword" in strategies:
        result = rerank_by_keyword(query, result)
    if "position" in strategies:
        result = rerank_by_position(result)
    return result
