"""Retrieval evaluation harness: hit-rate@k and MRR for each chunking strategy.

Run from the repository root:

    python backend/eval/run_eval.py [--k 5] [--chunk-size 120] [--overlap 20]

It reads documents from tests/fixtures/eval/docs and questions from
tests/fixtures/eval/questions.json. Each document is chunked with each
strategy and kept in memory. Chunks are ranked for each question by cosine
similarity of local sentence-transformers embeddings. A chunk is relevant
when it contains the question's expected phrase, ignoring whitespace and
case. The script does not call the Anthropic API.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from metrics import hit_rate_at_k, mean_reciprocal_rank  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures" / "eval"
STRATEGIES = ["fixed", "sentence", "paragraph"]


def normalise_space(text: str) -> str:
    return " ".join(text.split()).lower()


def load_documents() -> list[dict]:
    return [
        {"source": path.name, "page": 1, "text": path.read_text(encoding="utf-8")}
        for path in sorted((FIXTURES / "docs").glob("*.txt"))
    ]


def load_questions() -> list[dict]:
    return json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))


def unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def evaluate(strategy: str, documents: list[dict], questions: list[dict], args) -> tuple[list[list[bool]], int]:
    from ingestion.chunker import chunk_text
    from embeddings.embedder import embed_query, embed_texts

    chunks = chunk_text(
        documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_words=args.min_words,
        strategy=strategy,
    )
    if not chunks:
        raise SystemExit(f"strategy {strategy!r} produced no chunks; check --min-words")

    chunk_vectors = unit(np.array(embed_texts([c["text"] for c in chunks])))
    chunk_texts = [normalise_space(c["text"]) for c in chunks]

    per_query = []
    for item in questions:
        query_vector = unit(np.array(embed_query(item["question"])))
        order = np.argsort(-(chunk_vectors @ query_vector), kind="stable")
        expected = normalise_space(item["expected"])
        per_query.append([expected in chunk_texts[i] for i in order])
    return per_query, len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5, help="cutoff for hit-rate@k (default 5)")
    parser.add_argument("--chunk-size", type=int, default=120, help="window size in words for fixed chunking")
    parser.add_argument("--overlap", type=int, default=20, help="overlap in words for fixed chunking")
    parser.add_argument("--min-words", type=int, default=5, help="drop chunks shorter than this")
    args = parser.parse_args()

    documents = load_documents()
    questions = load_questions()
    if not documents or not questions:
        raise SystemExit("no documents or questions found under tests/fixtures/eval")

    print(f"{len(documents)} documents, {len(questions)} questions, k={args.k}")
    print(f"{'strategy':<12}{'chunks':>8}{'hit@' + str(args.k):>10}{'MRR':>10}")
    for strategy in STRATEGIES:
        per_query, n_chunks = evaluate(strategy, documents, questions, args)
        hit = hit_rate_at_k(per_query, args.k)
        mrr = mean_reciprocal_rank(per_query)
        print(f"{strategy:<12}{n_chunks:>8}{hit:>10.3f}{mrr:>10.3f}")


if __name__ == "__main__":
    main()
