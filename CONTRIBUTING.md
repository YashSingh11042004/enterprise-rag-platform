# Contributing to Enterprise RAG Platform

Thanks for taking the time to contribute. This project is a small polyglot RAG system: a FastAPI backend, a Go reverse-proxy gateway, a Rust chunking/BM25 CLI, a TypeScript API client and a static frontend. Contributions of any size are welcome, from typo fixes to new retrieval features.

Please read our [Code of Conduct](CODE_OF_CONDUCT.md) before participating.

## Ways to contribute

- **Pick an issue.** Start with issues labelled [`good first issue`](https://github.com/YashSingh11042004/enterprise-rag-platform/labels/good%20first%20issue). Issues labelled [`help wanted`](https://github.com/YashSingh11042004/enterprise-rag-platform/labels/help%20wanted) are larger and still open to anyone.
- **Report a bug** using the bug report template.
- **Suggest a feature** using the feature request template. For open-ended questions and ideas, use [GitHub Discussions](https://github.com/YashSingh11042004/enterprise-rag-platform/discussions).
- **Improve the docs.** Clear README and API documentation help everyone.

Before starting on a larger change, please open an issue or a discussion so we can agree on the approach. This avoids duplicate work.

## Development setup

The Python backend targets **Python 3.11** (the version used in CI).

```bash
git clone https://github.com/YashSingh11042004/enterprise-rag-platform.git
cd enterprise-rag-platform

# Full backend (includes sentence-transformers, ChromaDB and FastAPI)
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env     # optional: add ANTHROPIC_API_KEY for AI answers
uvicorn main:app --reload
```

The app serves the UI at http://localhost:8000/app and the API docs at http://localhost:8000/docs.

### Environment variables

Copy `.env.example` to `.env` (from `backend/`: `cp ../.env.example ../.env`) and adjust as needed. Never commit `.env` or a real API key.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | empty | Enables Claude-generated answers. Without it, the app returns retrieval-only answers. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model. No key needed. |
| `CHROMA_DIR` | `chroma_db` | Where ChromaDB stores its data. |
| `MAX_UPLOAD_SIZE_MB` | `50` | Maximum PDF upload size. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking window and overlap, in words. |
| `TOP_K_RESULTS` | `5` | Number of passages returned by a query when the request does not set `top_k`. |
| `DEFAULT_COLLECTION` | `default` | Collection searched when a query does not name one. |
| `RETRIEVAL_MODE` | `vector` | `vector` uses vector similarity only. `hybrid` also scores each chunk with BM25 and combines the two. |
| `HYBRID_BM25_WEIGHT` | `0.4` | Weight of the BM25 score in hybrid mode. The vector similarity gets the rest. |
| `CHUNK_ENGINE_BIN` | empty | Path to the Rust `chunk_engine` binary. Empty means `rust/chunk_engine/target/release/chunk_engine`. Needed only in hybrid mode. |

### Hybrid retrieval

Hybrid mode runs the Rust `chunk_engine` binary to score each chunk with BM25. Build it once:

```bash
cd rust/chunk_engine
cargo build --release
```

Then set `RETRIEVAL_MODE=hybrid`. If the binary is missing, queries fail with an error that says how to build it. The app does not silently fall back to vector-only retrieval. Hybrid mode currently scores every chunk in the collection, so it suits small and medium collections.

## Running the tests

Tests live in `tests/`.

```bash
pip install pytest==8.2.0

# Chunker, reranker and eval metric unit tests: pure Python, no ML dependencies.
# CI runs these in the `test` job.
pytest -q tests/test_chunker.py tests/test_reranker.py tests/test_eval_metrics.py

# API tests: need the full backend requirements installed.
# CI runs these in the `api-tests` job, against backend/requirements.txt.
pip install -r backend/requirements.txt
pytest -q tests/test_api.py tests/test_settings.py
```

Please make sure `tests/test_chunker.py`, `tests/test_reranker.py` and `tests/test_eval_metrics.py` pass before you open a pull request. If you change the API or the settings, also run `tests/test_api.py` and `tests/test_settings.py`. If you change behaviour in the backend, add or update a test for it.

### Retrieval evaluation

`backend/eval/run_eval.py` reports hit-rate@k and MRR for each chunking strategy, so you can see whether a change to chunking or retrieval improves answers. It runs locally, uses the embedding model, and does not call the Anthropic API.

```bash
pip install -r backend/requirements.txt
python backend/eval/run_eval.py --k 5
```

The labelled data is in `tests/fixtures/eval/`:

- `docs/*.txt` are the documents. They are invented, so they contain no real data.
- `questions.json` lists each question and an `expected` phrase. A retrieved chunk is relevant when it contains that phrase, ignoring case and whitespace.

To add a question, write a sentence the answer depends on and copy a phrase from it into `expected`. The phrase must appear in exactly one document, or the question can't be scored fairly. Check this with a search before you commit.

### Other components

| Component | Location | Build / check |
|---|---|---|
| Rust chunking and BM25 CLI | `rust/chunk_engine/` | `cargo build` (needs a Rust toolchain) |
| Go reverse-proxy gateway | `go/gateway/` | `go build ./...` (needs Go) |
| TypeScript API client | `typescript/` | `npm install && npm run typecheck` |

## Code style

- Python: follow the existing style in `backend/`. Keep functions small, add type hints to public functions, and prefer explicit errors (`ValueError`) over silently changing behaviour on bad input.
- No formatter or linter is configured yet. Adding one is welcome; please propose it in an issue first.
- Keep changes focused. One logical change per pull request.
- Do not commit `.env` files, API keys, uploaded PDFs or generated databases. `.gitignore` covers the usual cases; check `git status` before committing.

## Branch naming

Create branches from an up-to-date `main` and use a prefix that matches the change:

| Prefix | Use for | Example |
|---|---|---|
| `feature/` | New behaviour | `feature/paragraph-chunk-tests` |
| `fix/` | Bug fixes | `fix/reranker-substring-match` |
| `docs/` | Documentation only | `docs/contributing-guide` |
| `test/` | Tests only | `test/chunker-paragraph` |
| `chore/` | Build, CI, or housekeeping | `chore/gitignore-node-modules` |

Use lowercase words separated by hyphens.

## Commit messages

We use short [Conventional Commits](https://www.conventionalcommits.org/) prefixes, as in the existing history:

- `feat:` new behaviour
- `fix:` bug fix
- `docs:` documentation only
- `test:` tests only
- `chore:` tooling and maintenance

## Pull requests

1. Fork the repository (or create a branch if you have write access) and create a topic branch from `main`.
2. Make your change and run the tests listed above.
3. Open a pull request. The pull request template asks you to describe the change, how you tested it and any follow-up work.
4. Link the issue it resolves (for example `Closes #12`).
5. A maintainer will review the change. Please respond to review comments, and expect a few rounds for larger changes.

CI has two jobs, and both run on pushes to `main` and on every pull request:

- `test` runs `pytest -q tests/test_chunker.py tests/test_reranker.py`. It is fast and needs no ML dependencies.
- `api-tests` installs `backend/requirements.txt` and runs `pytest -q tests/test_api.py`. It is slower because it installs the ML dependencies.

Your pull request should pass both jobs before review.

### What makes a pull request acceptable

- **One logical change.** Unrelated changes belong in separate pull requests.
- **Linked to an issue** that was discussed, or labelled `good first issue` or `help wanted`.
- **Tested.** New behaviour has a test. A bug fix includes a test that fails before the fix.
- **Existing tests pass.** At minimum `pytest -q tests/test_chunker.py tests/test_reranker.py`. Run `tests/test_api.py` too if the API changed.
- **Documented** when behaviour, configuration, or setup changes.
- **No secrets or generated files.** No `.env`, API keys, `node_modules/`, `chroma_db/`, or uploaded PDFs.
- **No new dependency** without a clear justification in the description.
- **No drive-by reformatting** of code the change does not otherwise touch.

## Reporting security issues

Please do not open a public issue for security vulnerabilities. Contact the maintainer privately through their GitHub profile at https://github.com/YashSingh11042004 first.
