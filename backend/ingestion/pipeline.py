"""End-to-end document ingestion pipeline."""
import time
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from config import get_settings
from database import crud
from embeddings.embedder import embed_texts
from ingestion.chunker import chunk_text
from ingestion.document_loader import NoExtractableTextError, load_pdf
from vectorstore.chroma_store import add_chunks, get_or_create_collection

settings = get_settings()


def run_ingestion_pipeline(
    db: Session,
    file_path: str,
    original_filename: str,
    file_size: int,
    collection_name: str = "default",
    chunking_strategy: str = "fixed",
) -> dict[str, Any]:
    t0 = time.monotonic()
    document_id = str(uuid.uuid4())

    doc = crud.upsert_document(
        db, document_id, original_filename, collection_name, file_size
    )
    crud.get_or_create_collection_meta(db, collection_name)

    try:
        pages = load_pdf(file_path)
        if not pages:
            raise NoExtractableTextError(
                "No extractable text found in PDF. It may be scanned or blank; OCR is not supported yet."
            )

        chunks = chunk_text(
            pages,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            min_words=settings.min_chunk_words,
            strategy=chunking_strategy,
        )

        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)
        add_chunks(chunks, embeddings, collection_name=collection_name)

        crud.complete_document_ingest(
            db, document_id,
            chunk_count=len(chunks),
            page_count=len(pages),
        )

        elapsed = round((time.monotonic() - t0) * 1000, 2)
        return {
            "document_id": document_id,
            "filename": original_filename,
            "collection": collection_name,
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "processing_time_ms": elapsed,
            "message": f"Successfully ingested {len(chunks)} chunks into '{collection_name}'",
        }

    except Exception as exc:
        crud.complete_document_ingest(
            db, document_id,
            chunk_count=0,
            error_message=str(exc),
        )
        raise
