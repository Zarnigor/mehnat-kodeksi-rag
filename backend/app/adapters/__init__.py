"""Vector store adapters and a factory to build them by name."""

from app.core.config import Settings
from app.ports.vector_store import VectorStore

STORE_NAMES = ("qdrant", "milvus")


def make_store(name: str, settings: Settings, collection: str | None = None) -> VectorStore:
    """Build the adapter for 'qdrant' or 'milvus'."""
    if name == "qdrant":
        from app.adapters.qdrant_store import QdrantStore

        return QdrantStore(settings, collection)
    if name == "milvus":
        from app.adapters.milvus_store import MilvusStore

        return MilvusStore(settings, collection)
    raise ValueError(f"unknown store {name!r}; expected one of {STORE_NAMES}")
