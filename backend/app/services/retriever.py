"""Query embedding + vector search, with uniform error handling for both DBs."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.domain.models import Embedding, SearchFilters, SearchHit
from app.ports.vector_store import VectorStore
from app.services.embedder import QueryEmbedder

DbName = Literal["qdrant", "milvus"]
Mode = Literal["dense", "hybrid"]


class VectorStoreUnavailableError(RuntimeError):
    """A vector DB could not be reached or failed while searching."""

    def __init__(self, db: str, message: str) -> None:
        """Remember which DB failed."""
        super().__init__(f"{db}: {message}")
        self.db = db
        self.message = message


class AllVectorStoresUnavailableError(RuntimeError):
    """Every vector DB failed; `failures` maps DB name to its error message."""

    def __init__(self, failures: dict[str, str]) -> None:
        """Keep the per-DB messages."""
        super().__init__("; ".join(f"{db}: {msg}" for db, msg in failures.items()))
        self.failures = failures


@dataclass(frozen=True)
class RetrievalResult:
    """Hits plus the time spent searching (embedding is timed separately)."""

    hits: list[SearchHit]
    search_ms: float


class Retriever:
    """Embeds queries once and runs identical searches against either DB."""

    def __init__(self, get_store: Callable[[str], VectorStore], embedder: QueryEmbedder) -> None:
        """Create a retriever; get_store builds (or returns a cached) store by name."""
        self._get_store = get_store
        self._embedder = embedder

    def embed(self, query: str) -> tuple[Embedding, float]:
        """Embed a query; return the embedding and elapsed milliseconds."""
        start = time.perf_counter()
        emb = self._embedder.embed(query)
        return emb, (time.perf_counter() - start) * 1000

    def search(
        self,
        db: DbName,
        mode: Mode,
        emb: Embedding,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> RetrievalResult:
        """Search one DB with a precomputed embedding; time only the DB work."""
        start = time.perf_counter()
        try:
            store = self._get_store(db)
            if mode == "dense":
                hits = store.search_dense(emb.dense, top_k, filters)
            else:
                hits = store.search_hybrid(
                    emb.dense, (emb.sparse_indices, emb.sparse_values), top_k, filters
                )
        except Exception as exc:  # noqa: BLE001 - any client/connection failure
            raise VectorStoreUnavailableError(db, f"{type(exc).__name__}: {exc}") from exc
        return RetrievalResult(hits, (time.perf_counter() - start) * 1000)

    def health(self, db: DbName) -> dict[str, object]:
        """Return {'status': 'ok', 'count': n} or {'status': 'down', 'error': ...}."""
        try:
            return {"status": "ok", "count": self._get_store(db).count()}
        except Exception as exc:  # noqa: BLE001
            return {"status": "down", "error": f"{type(exc).__name__}: {exc}"}
