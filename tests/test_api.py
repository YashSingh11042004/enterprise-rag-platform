import io
import sys
import os

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

os.environ.setdefault("CHROMA_DIR", "/tmp/test_chroma_rag")


from main import app
import main


@pytest.fixture(scope="module")
def client():
    # Entering the context runs the app's startup hook, which creates the DB tables.
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "features" in d


def test_ingest_no_file(client):
    r = client.post("/ingest")
    assert r.status_code == 422


def test_ingest_wrong_type(client):
    r = client.post(
        "/ingest",
        files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert r.status_code == 400


def test_query_empty_question(client):
    r = client.post("/query", json={"question": "", "collection": "default"})
    assert r.status_code == 400


def test_query_no_documents(client):
    r = client.post("/query", json={"question": "What is this?", "collection": "nonexistent_test_col"})
    assert r.status_code == 200
    d = r.json()
    assert "answer" in d
    assert "sources" in d


def test_get_collections(client):
    r = client.get("/collections")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_ingest_rejects_unknown_strategy_before_processing(client, monkeypatch, tmp_path):
    monkeypatch.setitem(app.dependency_overrides, main.get_db, lambda: None)
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(main, "get_rag_stats", lambda db: {})
    calls = []
    monkeypatch.setattr(main, "run_ingestion_pipeline", lambda *a, **kw: calls.append(kw))

    supported = client.get("/health").json()["features"]["chunking_strategies"]
    assert supported == ["fixed", "sentence", "paragraph"]
    response = client.post(
        "/ingest?chunking_strategy=bogus",
        files={"file": ("test.pdf", b"pdf", "application/pdf")},
    )

    assert response.status_code == 400
    assert all(strategy in response.json()["detail"] for strategy in supported)
    assert calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("strategy", ["fixed", "sentence", "paragraph"])
def test_ingest_passes_supported_strategy_to_pipeline(client, monkeypatch, tmp_path, strategy):
    monkeypatch.setitem(app.dependency_overrides, main.get_db, lambda: None)
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(
        main, "run_ingestion_pipeline", lambda *args, **kwargs: {"strategy": kwargs["chunking_strategy"]}
    )
    response = client.post(
        f"/ingest?chunking_strategy={strategy}",
        files={"file": ("test.pdf", b"pdf", "application/pdf")},
    )
    assert response.status_code == 200
    assert response.json() == {"strategy": strategy}
