"""Settings must reach the code that uses them (see #4)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import Settings, get_settings  # noqa: E402
from models.schemas import QueryRequest  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_embedding_model_is_read_from_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "my-embedder")
    assert Settings().embedding_model == "my-embedder"


def test_embedding_model_is_read_from_dotenv_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("EMBEDDING_MODEL=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert Settings().embedding_model == "from-dotenv"


def test_query_defaults_come_from_settings(monkeypatch):
    monkeypatch.setenv("TOP_K_RESULTS", "7")
    monkeypatch.setenv("DEFAULT_COLLECTION", "docs")
    req = QueryRequest(question="what is this?")
    assert req.top_k == 7
    assert req.collection == "docs"


def test_explicit_query_values_override_settings(monkeypatch):
    monkeypatch.setenv("TOP_K_RESULTS", "7")
    req = QueryRequest(question="q", top_k=2, collection="other")
    assert req.top_k == 2
    assert req.collection == "other"


def test_get_model_loads_the_configured_embedding_model(monkeypatch):
    import embeddings.embedder as embedder

    loaded = []
    monkeypatch.setattr(embedder, "SentenceTransformer", lambda name: loaded.append(name) or object())
    monkeypatch.setenv("EMBEDDING_MODEL", "configured-model")
    embedder.get_model.cache_clear()
    try:
        embedder.get_model()
    finally:
        embedder.get_model.cache_clear()
    assert loaded == ["configured-model"]
