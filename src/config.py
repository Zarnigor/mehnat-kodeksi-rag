"""Central configuration, read from environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Data
    data_path: Path = Path(_env("DATA_PATH", "data/labor_code_uz.jsonl"))
    questions_path: Path = Path(_env("QUESTIONS_PATH", "data/questions.json"))
    results_dir: Path = Path(_env("RESULTS_DIR", "results"))
    cache_dir: Path = Path(_env("CACHE_DIR", "results/cache"))

    # Embedding
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-m3")
    embed_batch_size: int = int(_env("EMBED_BATCH_SIZE", "16"))
    max_seq_length: int = int(_env("MAX_SEQ_LENGTH", "512"))

    # Evaluation
    top_k: int = int(_env("TOP_K", "5"))

    # Vector DBs
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    weaviate_host: str = _env("WEAVIATE_HOST", "localhost")
    weaviate_http_port: int = int(_env("WEAVIATE_HTTP_PORT", "8080"))
    weaviate_grpc_port: int = int(_env("WEAVIATE_GRPC_PORT", "50051"))
    milvus_uri: str = _env("MILVUS_URI", "http://localhost:19530")

    collection: str = _env("COLLECTION", "mehnat_kodeksi")


settings = Settings()