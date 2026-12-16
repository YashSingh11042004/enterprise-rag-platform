"""Hybrid retrieval: BM25 scores from the Rust chunk_engine binary, fused with vector similarity.

Standard library only, so the tests run without the ML dependencies.
"""
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_binary() -> Path:
    name = "chunk_engine.exe" if os.name == "nt" else "chunk_engine"
    return REPO_ROOT / "rust" / "chunk_engine" / "target" / "release" / name


def resolve_binary(configured: Optional[str] = None) -> Path:
    path = Path(configured) if configured else default_binary()
    if not path.is_file():
        raise RuntimeError(
            f"chunk_engine binary not found at {path}. Build it with "
            "'cargo build --release' in rust/chunk_engine, or set CHUNK_ENGINE_BIN."
        )
    return path


def bm25_scores(query: str, texts: Sequence[str], binary: Path) -> list[float]:
    """BM25 score for each text, in the same order as the input."""
    if not texts:
        return []
    proc = subprocess.run(
        [str(binary), "bm25", "--query", query],
        input=json.dumps(list(texts)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"chunk_engine bm25 failed with exit code {proc.returncode}: {proc.stderr.strip()}"
        )
    scores = [0.0] * len(texts)
    # The binary returns scores sorted by value, so match each one by chunk_index.
    for entry in json.loads(proc.stdout)["scores"]:
        scores[entry["chunk_index"]] = float(entry["score"])
    return scores


def _min_max(values: Sequence[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def fuse_scores(vector_scores: Sequence[float], bm25: Sequence[float], bm25_weight: float = 0.4) -> list[float]:
    """Weighted sum of min-max normalised vector similarity and max-normalised BM25."""
    if not 0.0 <= bm25_weight <= 1.0:
        raise ValueError(f"bm25_weight must be between 0 and 1, got {bm25_weight}")
    vector_norm = _min_max(vector_scores)
    top = max(bm25) if bm25 else 0.0
    keyword_norm = [b / top if top > 0 else 0.0 for b in bm25]
    return [(1 - bm25_weight) * v + bm25_weight * k for v, k in zip(vector_norm, keyword_norm)]


def hybrid_rank(
    question: str,
    items: list[dict[str, Any]],
    top_k: int,
    binary: Optional[str] = None,
    bm25_weight: float = 0.4,
) -> list[dict[str, Any]]:
    """Re-rank items (each with 'text' and a vector 'score') by the fused score."""
    if not items:
        return []
    keyword = bm25_scores(question, [item["text"] for item in items], resolve_binary(binary))
    fused = fuse_scores([float(item["score"]) for item in items], keyword, bm25_weight)
    order = sorted(range(len(items)), key=lambda i: (-fused[i], i))
    return [
        {**items[i], "bm25_score": round(keyword[i], 4), "fused_score": round(fused[i], 4)}
        for i in order[:top_k]
    ]


def hybrid_retrieve(
    question: str,
    query_embedding: list[float],
    top_k: int,
    collection_name: str,
    binary: Optional[str] = None,
    bm25_weight: float = 0.4,
) -> list[dict[str, Any]]:
    """Rank every chunk in the collection with the hybrid score and return the top_k."""
    from vectorstore.chroma_store import collection_stats, query_collection

    total = collection_stats(collection_name)["chunk_count"]
    if total == 0:
        return []
    items = query_collection(query_embedding, top_k=total, collection_name=collection_name)
    return hybrid_rank(question, items, top_k, binary=binary, bm25_weight=bm25_weight)
