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


@pytest.mark.parametrize("payload,expected", [({}, "default"), ({"template": "legal"}, "legal")])
def test_query_passes_selected_template(client, monkeypatch, payload, expected):
    monkeypatch.setitem(app.dependency_overrides, main.get_db, lambda: None)
    monkeypatch.setattr(main, "embed_query", lambda query: [0.1])
    monkeypatch.setattr(main, "query_collection", lambda *a, **kw: [{"text": "text", "source": "doc", "score": 0.9}])
    calls = []
    def fake_rag(question, chunks, template, rerank):
        calls.append(template)
        return {"answer": "ok", "chunks": chunks, "model_used": "test", "processing_time_ms": 0}
    monkeypatch.setattr(main, "run_rag", fake_rag)
    monkeypatch.setattr(main, "save_query", lambda *a, **kw: None)
    response = client.post("/query", json={"question": "question", **payload})
    assert response.status_code == 200
    assert calls == [expected]


def test_query_rejects_unknown_template(client, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, main.get_db, lambda: None)
    response = client.post("/query", json={"question": "question", "template": "missing"})
    assert response.status_code == 422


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
