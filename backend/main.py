"""
Enterprise RAG Platform — FastAPI application entry point.
"""
import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from fastapi import Depends

from config import get_settings
from database.crud import (
    complete_document_ingest,
    delete_document,
    get_document_by_id,
    get_or_create_collection_meta,
    get_rag_stats,
    list_collections_meta,
    list_documents,
    list_query_history,
    save_query,
    upsert_document,
)
from database.session import get_db, init_db
from embeddings.embedder import embed_query, embed_texts
from ingestion.chunker import CHUNKING_STRATEGIES, chunk_text
from ingestion.document_loader import load_pdf
from ingestion.pipeline import run_ingestion_pipeline
from middleware.logging_middleware import LoggingMiddleware
from models.schemas import QueryRequest
from rag.hybrid import hybrid_retrieve
from rag.retriever import run_rag
from vectorstore.chroma_store import (
    add_chunks,
    collection_stats,
    get_client,
    list_collections,
    query_collection,
)

load_dotenv()
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade Retrieval-Augmented Generation platform. "
        "Ingest PDFs, build a searchable knowledge base, and query it with AI-powered Q&A."
    ),
    openapi_tags=[
        {"name": "Health", "description": "System health and statistics"},
        {"name": "Ingestion", "description": "Document ingestion and management"},
        {"name": "Query", "description": "RAG question answering"},
        {"name": "Collections", "description": "Collection management"},
        {"name": "History", "description": "Query history"},
    ],
)

app.add_middleware(LoggingMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


@app.on_event("startup")
async def startup():
    init_db()
    Path(settings.upload_dir).mkdir(exist_ok=True)


@app.get("/", tags=["Health"])
def root():
    return {"message": settings.app_name, "version": settings.app_version, "docs": "/docs", "ui": "/app"}


@app.get("/health", tags=["Health"])
def health(db: Session = Depends(get_db)):
    stats = get_rag_stats(db)
    return {
        "status": "ok",
        "version": settings.app_version,
        "features": {
            "pdf_ingestion": True,
            "local_embeddings": True,
            "anthropic_rag": bool(settings.anthropic_api_key),
            "reranking": True,
            "query_history": True,
            "multi_collection": True,
            "chunking_strategies": CHUNKING_STRATEGIES,
        },
        "usage": stats,
    }


@app.get("/stats", tags=["Health"])
def stats(db: Session = Depends(get_db)):
    return get_rag_stats(db)


# --- Ingestion ---

@app.post("/ingest", tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(...),
    collection: str = Query("default"),
    chunking_strategy: str = Query("fixed", description="One of: " + ", ".join(CHUNKING_STRATEGIES)),
    db: Session = Depends(get_db),
):
    if chunking_strategy not in CHUNKING_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown chunking strategy {chunking_strategy!r}; choose from: {', '.join(CHUNKING_STRATEGIES)}",
        )
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_size_mb}MB limit")

    tmp = Path(settings.upload_dir) / f"{uuid.uuid4()}.pdf"
    try:
        tmp.write_bytes(content)
        result = run_ingestion_pipeline(
            db, str(tmp), file.filename, len(content),
            collection_name=collection,
            chunking_strategy=chunking_strategy,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)

    return result


@app.get("/documents", tags=["Ingestion"])
def list_docs(
    collection: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    docs, total = list_documents(db, collection_name=collection, skip=skip, limit=limit)
    return {
        "total": total, "skip": skip, "limit": limit,
        "items": [
            {
                "document_id": d.document_id,
                "filename": d.filename,
                "collection": d.collection_name,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "status": d.status,
                "created_at": d.created_at,
            }
            for d in docs
        ],
    }


@app.delete("/documents/{document_id}", tags=["Ingestion"])
def delete_doc(document_id: str, db: Session = Depends(get_db)):
    if not delete_document(db, document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {document_id} deleted from registry"}


# --- Query ---

@app.post("/query", tags=["Query"])
def query_rag(req: QueryRequest, db: Session = Depends(get_db)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    query_emb = embed_query(req.question)
    settings = get_settings()
    if settings.retrieval_mode == "hybrid":
        chunks = hybrid_retrieve(
            req.question,
            query_emb,
            top_k=req.top_k,
            collection_name=req.collection,
            binary=settings.chunk_engine_bin or None,
            bm25_weight=settings.hybrid_bm25_weight,
        )
    else:
        chunks = query_collection(query_emb, top_k=req.top_k, collection_name=req.collection)

    if not chunks:
        return {
            "answer": "No documents found in the knowledge base. Please ingest documents first.",
            "sources": [],
            "model_used": "none",
            "processing_time_ms": 0,
        }

    result = run_rag(
        req.question, chunks,
        template=getattr(req, "template", "default"),
        rerank=True,
    )

    save_query(
        db,
        question=req.question,
        answer=result["answer"],
        collection_name=req.collection,
        model_used=result["model_used"],
        top_k=req.top_k,
        source_count=len(result["chunks"]),
        relevance_scores=[c.get("score", 0) for c in result["chunks"]],
        processing_time_ms=result["processing_time_ms"],
    )

    return {
        "answer": result["answer"],
        "sources": result["chunks"],
        "model_used": result["model_used"],
        "processing_time_ms": result["processing_time_ms"],
    }


# --- Collections ---

@app.get("/collections", tags=["Collections"])
def get_collections(db: Session = Depends(get_db)):
    cols = list_collections_meta(db)
    return [
        {
            "name": c.name,
            "description": c.description,
            "document_count": c.document_count,
            "chunk_count": c.total_chunks,
            "created_at": c.created_at,
        }
        for c in cols
    ]


@app.delete("/collections/{name}", tags=["Collections"])
def delete_collection(name: str):
    try:
        get_client().delete_collection(name)
        return {"message": f"Collection '{name}' deleted from vector store"}
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- History ---

@app.get("/history", tags=["History"])
def query_history(
    collection: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    items, total = list_query_history(db, collection_name=collection, skip=skip, limit=limit)
    return {
        "total": total, "skip": skip, "limit": limit,
        "items": [
            {
                "id": q.id,
                "question": q.question,
                "answer": q.answer[:300] + "..." if q.answer and len(q.answer) > 300 else q.answer,
                "collection": q.collection_name,
                "model_used": q.model_used,
                "source_count": q.source_count,
                "processing_time_ms": q.processing_time_ms,
                "created_at": q.created_at,
            }
            for q in items
        ],
    }
