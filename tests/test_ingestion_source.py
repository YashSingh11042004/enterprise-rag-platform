"""Offline checks for PDF source names in stored chunks and query results."""
import os
import sys
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import main
from ingestion import document_loader, pipeline
from vectorstore import chroma_store


class MemoryCollection:
    def add(self, ids, embeddings, documents, metadatas):
        self.documents = documents
        self.metadatas = metadatas

    def count(self):
        return len(self.documents)

    def query(self, **kwargs):
        return {
            "documents": [self.documents],
            "metadatas": [self.metadatas],
            "distances": [[0.1] * len(self.documents)],
        }


def fake_pdf(monkeypatch):
    pdf = MagicMock()
    pdf.pages = [MagicMock(extract_text=lambda: " ".join(["report"] * 30))]
    context = MagicMock()
    context.__enter__.return_value = pdf
    monkeypatch.setattr(document_loader.pdfplumber, "open", lambda path: context)


def test_load_pdf_without_source_uses_path_name(monkeypatch):
    fake_pdf(monkeypatch)
    assert document_loader.load_pdf("/tmp/random-id.pdf")[0]["source"] == "random-id.pdf"


def test_upload_filename_reaches_chunks_and_query_sources(monkeypatch):
    fake_pdf(monkeypatch)
    collection = MemoryCollection()
    monkeypatch.setattr(chroma_store, "get_or_create_collection", lambda name: collection)
    monkeypatch.setattr(pipeline.crud, "upsert_document", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline.crud, "get_or_create_collection_meta", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline.crud, "complete_document_ingest", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[0.1] for _ in texts])
    monkeypatch.setattr(main, "embed_query", lambda query: [0.1])
    monkeypatch.setattr(main, "save_query", lambda *a, **kw: None)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    pipeline.run_ingestion_pipeline(None, "/tmp/random-id.pdf", "report.pdf", 123)
    assert collection.metadatas[0]["source"] == "report.pdf"
    response = TestClient(main.app).post("/query", json={"question": "report"})
    assert response.status_code == 200
    assert response.json()["sources"][0]["source"] == "report.pdf"
    assert "report.pdf" in response.json()["answer"]
