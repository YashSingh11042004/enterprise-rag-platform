from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Enterprise RAG Platform"
    app_version: str = "1.0.0"

    # AI
    anthropic_api_key: str = ""
    rag_model: str = "claude-sonnet-4-6"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Vector store
    chroma_dir: str = "chroma_db"
    default_collection: str = "default"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_words: int = 20

    # Retrieval
    top_k_results: int = 5
    retrieval_mode: Literal["vector", "hybrid"] = "vector"
    hybrid_bm25_weight: float = 0.4
    chunk_engine_bin: str = ""

    # Storage
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 50
    database_url: str = "sqlite:///./rag_platform.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
