"""Vector store port: the interface both Qdrant and Milvus adapters implement."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.domain.models import Chunk, Embedding, IndexReport, SearchFilters, SearchHit


class VectorStore(Protocol):
    """A collection holding one dense (1024-d, cosine) and one sparse vector per chunk."""

    name: str

    def create_collection(self) -> None:
        """Create the collection and its indexes if they do not exist (idempotent)."""
        ...

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Embedding]) -> None:
        """Insert or overwrite chunks by their stable id."""
        ...

    def search_dense(
        self, dense: np.ndarray, top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        """Return the top_k articles by dense cosine similarity (deduped by article_key)."""
        ...

    def search_hybrid(
        self,
        dense: np.ndarray,
        sparse: tuple[np.ndarray, np.ndarray],
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        """Return the top_k articles by RRF fusion of dense and sparse results."""
        ...

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...

    def article_keys(self) -> set[str]:
        """Return the distinct article_key values stored in the collection."""
        ...

    def index_report(self) -> IndexReport:
        """Describe the dense index as the DB reports it (type, params, build state)."""
        ...

    def server_version(self) -> str:
        """Return the DB server version."""
        ...

    def drop(self) -> None:
        """Delete the collection if it exists."""
        ...
