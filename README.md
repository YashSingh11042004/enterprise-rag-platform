# Enterprise RAG Platform

[![CI](https://github.com/YashSingh11042004/enterprise-rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/YashSingh11042004/enterprise-rag-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6446)
![Claude](https://img.shields.io/badge/Claude-D97757?logo=anthropic&logoColor=white)

A Retrieval-Augmented Generation (RAG) system for asking questions over your own PDFs and getting **answers with citations** back to the source pages.

## Features
- **PDF ingestion** — upload, extract and chunk documents automatically
- **Local embeddings** — `sentence-transformers` (`all-MiniLM-L6-v2`), no API key needed
- **ChromaDB vector store** — persistent, multi-collection
- **Reranking** — retrieved chunks are reranked before answer generation
- **Cited answers** — every answer is grounded in retrieved chunks and shows its sources
- **Claude optional** — falls back to retrieval-only answers when no API key is set
- **Web UI** — drag-and-drop ingestion, live querying, source highlighting

## Architecture
```mermaid
flowchart LR
    subgraph Ingestion
      P[PDF] --> X[Text extraction] --> C[Chunking] --> E[Embeddings] --> V[(ChromaDB)]
    end
    subgraph Query
      Q[Question] --> QE[Embed] --> S[Vector search] --> R[Rerank] --> LLM[Claude] --> A[Answer + citations]
    end
    V --> S
```

## Polyglot components
| Component | Language | Purpose |
|---|---|---|
| `backend/` | Python (FastAPI) | Ingestion, retrieval, reranking, REST API |
| `go/gateway/` | Go | Reverse proxy with per-IP rate limiting, LRU response cache and circuit breaker |
| `rust/chunk_engine/` | Rust | Fast chunking and BM25 / hybrid BM25+semantic ranking CLI |
| `typescript/` | TypeScript | Typed API client |

## Quick start
```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # optional: add ANTHROPIC_API_KEY for AI answers
uvicorn main:app --reload
```
Open http://localhost:8000/app, upload PDFs, then ask questions. API docs at http://localhost:8000/docs.

## API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status |
| POST | `/ingest?collection=name` | Ingest a PDF |
| POST | `/query` | RAG question answering |
| GET | `/collections` | List collections |
| DELETE | `/collections/{name}` | Delete a collection |

## Tests
```bash
pip install pytest
pytest -q tests/test_chunker.py
```
CI runs the chunker unit tests on every push and pull request.

## Roadmap
- [x] Retrieval evaluation harness (hit-rate / MRR on a labelled question set)
- [ ] Hybrid search wired end to end through the Rust BM25 engine
- [ ] OCR for scanned PDFs

## Contributing

Contributions are welcome. Start with the [contributing guide](CONTRIBUTING.md), which covers local setup, running the tests and the pull request process.

- Browse [`good first issue`](https://github.com/YashSingh11042004/enterprise-rag-platform/labels/good%20first%20issue) for small, well-scoped tasks.
- Browse [`help wanted`](https://github.com/YashSingh11042004/enterprise-rag-platform/labels/help%20wanted) for larger items, such as the roadmap above.
- Ask questions or share ideas in [Discussions](https://github.com/YashSingh11042004/enterprise-rag-platform/discussions).

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## License
[MIT](LICENSE)

## Extended modules
The following standalone, offline-testable packages extend the RAG pipeline. They are covered by tests in `tests/` and are not yet wired into the query path.

| Package | Purpose |
|---|---|
| `backend/query` | Query normalization with typo correction (bounded Levenshtein), intent rules, compound-question decomposition, query expansion, reciprocal rank fusion |
| `backend/context` | Token-budgeted context packing with MMR diversity, citation index, near-duplicate removal, merge and budgets |
| `backend/grounding` | Claim-level lexical groundedness, citation validation, numeric checks, guardrails with insufficient-context fallback |
| `backend/cache` | Thread-safe LRU with TTL and a semantic answer cache with tag invalidation |
| `backend/ingest_ext` | Simhash near-duplicate detection, incremental ingestion manifest, language detection, metadata heuristics |
| `backend/retrieval_metrics` | nDCG, MRR, recall@k and friends, paired bootstrap run comparison, Markdown reports |
| `backend/feedback` | SQLite answer-feedback store, satisfaction analytics, query log with nearest-rank latency percentiles |

Run them with: `python -m pytest -q tests/test_query_ext.py tests/test_context_ext.py tests/test_grounding.py tests/test_cache_ext.py tests/test_ingest_ext.py tests/test_retrieval_metrics.py tests/test_feedback.py`
