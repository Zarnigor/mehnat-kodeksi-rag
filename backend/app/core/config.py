"""Application settings loaded from environment variables and the repo-root .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed settings shared by both vector stores so the comparison stays fair."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_http_port: int = 6333
    qdrant_grpc_port: int = 6334

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_health_port: int = 9091
    # Read consistency for Milvus searches (API and benchmark). Data is static while serving and
    # measuring, so Bounded (Milvus' default) returns the same results as Strong without
    # Strong's per-call timestamp-sync wait.
    milvus_consistency_level: Literal["Strong", "Bounded", "Session", "Eventually"] = "Bounded"

    # Shared index parameters (identical for both DBs)
    distance_metric: str = "cosine"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 200
    hnsw_ef_search: int = 128
    rrf_k: int = 60
    top_k: int = 5
    # Candidates fetched per leg (dense / sparse) before dedupe and fusion; same for both DBs.
    candidate_k: int = 50
    # Results requested per search in evaluation (MRR is computed over the top 10).
    eval_top_k: int = 10
    collection_name: str = "mehnat_kodeksi"
    upsert_batch_size: int = 64
    dense_dim: int = 1024
    max_chunk_tokens: int = 2000

    # Data and embeddings
    embed_model: str = "BAAI/bge-m3"
    embed_batch_size: int = 16
    embed_max_length: int = 8192
    articles_path: Path = REPO_ROOT / "data" / "labor_code_uz.jsonl"
    eval_questions_path: Path = REPO_ROOT / "data" / "eval_questions.jsonl"
    embeddings_path: Path = REPO_ROOT / "data" / "embeddings.npz"

    # LLM
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 4096
    # Thinking depth; empty string omits the parameter (needed for models without effort).
    llm_effort: str = "low"
    # Server-side refusal fallback ("default" mode); a no-op on models without support.
    llm_fallbacks: bool = True
    anthropic_api_key: str = Field(default="", repr=False)

    # API
    frontend_origin: str = "http://localhost:3000"
    max_top_k: int = 20

    @property
    def qdrant_url(self) -> str:
        """Return the Qdrant HTTP URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_http_port}"

    @property
    def milvus_uri(self) -> str:
        """Return the Milvus gRPC URI."""
        return f"http://{self.milvus_host}:{self.milvus_port}"

    @property
    def milvus_health_url(self) -> str:
        """Return the Milvus health endpoint URL."""
        return f"http://{self.milvus_host}:{self.milvus_health_port}/healthz"


def get_settings() -> Settings:
    """Build settings from the current environment."""
    return Settings()
