"""Adapters and factories: vector stores by name, the LLM client by configured provider."""

from app.core.config import Settings
from app.ports.llm import LLMClient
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


def make_llm(settings: Settings) -> LLMClient | None:
    """Build the client for LLM_PROVIDER, or None if that provider's API key is not set."""
    if not settings.llm_api_key:
        return None
    if settings.llm_provider == "gemini":
        from app.adapters.gemini_llm import GeminiLLM

        return GeminiLLM(settings)
    from app.adapters.anthropic_llm import AnthropicLLM

    return AnthropicLLM(settings)
