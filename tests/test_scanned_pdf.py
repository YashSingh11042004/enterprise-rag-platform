"""Exercise PDF ingestion without external models or services."""
import io
import os
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import main
from ingestion import pipeline


def text_pdf():
    text = " ".join(["document"] * 30)
    content = f"BT /F1 12 Tf 10 70 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(result)
    result.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        result.extend(f"{offset:010} 00000 n \n".encode())
    result.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(result)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, lambda: None)
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(pipeline.crud, "upsert_document", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline.crud, "get_or_create_collection_meta", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline.crud, "complete_document_ingest", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[0.1] for _ in texts])
    monkeypatch.setattr(pipeline, "add_chunks", lambda *a, **kw: None)
    return TestClient(main.app)


def test_image_only_pdf_returns_actionable_error_and_cleans_upload(client, tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(image, format="PDF")
    response = client.post("/ingest", files={"file": ("scan.pdf", image.getvalue(), "application/pdf")})
    assert response.status_code == 422
    assert "OCR" in response.json()["detail"]
    assert not list(tmp_path.iterdir())


def test_text_pdf_still_ingests(client, tmp_path):
    response = client.post("/ingest", files={"file": ("text.pdf", text_pdf(), "application/pdf")})
    assert response.status_code == 200
    assert response.json()["chunk_count"] > 0
    assert not list(tmp_path.iterdir())


def test_other_pipeline_errors_remain_server_errors(client, monkeypatch, tmp_path):
    def fail(_texts):
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(pipeline, "embed_texts", fail)
    response = client.post("/ingest", files={"file": ("text.pdf", text_pdf(), "application/pdf")})
    assert response.status_code == 500
    assert not list(tmp_path.iterdir())
