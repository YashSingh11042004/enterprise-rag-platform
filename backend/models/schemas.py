from pydantic import BaseModel
from typing import Any, Literal, Optional


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    message: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    collection: str = "default"
    template: Literal["default", "analyst", "legal", "technical"] = "default"


class SourceChunk(BaseModel):
    text: str
    source: str
    page: Optional[int] = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model_used: str


class CollectionInfo(BaseModel):
    name: str
    document_count: int
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    version: str
    features: dict[str, Any]
