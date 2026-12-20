from pydantic import BaseModel, Field
from typing import Any, Literal, Optional

from config import get_settings


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    message: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default_factory=lambda: get_settings().top_k_results)
    collection: str = Field(default_factory=lambda: get_settings().default_collection)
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
