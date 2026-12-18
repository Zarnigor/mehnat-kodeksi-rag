"""Qdrant implementation of the VectorStore port."""

import uuid
from collections.abc import Sequence

import httpx
import numpy as np
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.domain.models import Chunk, Embedding, IndexReport, SearchFilters, SearchHit
from app.domain.ranking import dedupe_top_k, rrf_fuse

DENSE = "dense"
SPARSE = "sparse"
PAYLOAD_FIELDS = (
    "chunk_id", "article_no", "article_key", "chapter", "section", "title", "url",
    "version_date", "text",
)  # fmt: skip
# Qdrant point ids must be uint64 or UUID: derive a stable UUID from the chunk id.
_ID_NAMESPACE = uuid.UUID("5b8f0c3e-6a43-4a8e-9a49-2f0e3d1c7a10")


def point_id(chunk_id: str) -> str:
    """Return the deterministic Qdrant point id for a chunk id."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


class QdrantStore:
    """Dense + sparse named vectors in one Qdrant collection."""

    name = "qdrant"

    def __init__(self, settings: Settings, collection: str | None = None) -> None:
        """Connect to Qdrant using the shared settings."""
        self.s = settings
        self.collection = collection or settings.collection_name
        self.client = QdrantClient(url=settings.qdrant_url, timeout=60)

    def create_collection(self) -> None:
        """Create the collection with HNSW (dense) and an inverted index (sparse)."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.s.dense_dim,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=self.s.hnsw_m,
                        ef_construct=self.s.hnsw_ef_construct,
                        # Defaults (10 MB) would make Qdrant brute-force a corpus this small;
                        # force HNSW so both DBs search the same kind of index.
                        full_scan_threshold=10,
                    ),
                )
            },
            sparse_vectors_config={
                SPARSE: models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
            },
            # Build the HNSW graph regardless of segment size (default threshold is 20 MB).
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1),
        )
        self.client.create_payload_index(
            self.collection, "article_no", field_schema=models.PayloadSchemaType.INTEGER
        )

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Embedding]) -> None:
        """Upsert points in batches; waits until each batch is applied."""
        points = [
            models.PointStruct(
                id=point_id(c.id),
                vector={
                    DENSE: e.dense.tolist(),
                    SPARSE: models.SparseVector(
                        indices=e.sparse_indices.tolist(), values=e.sparse_values.tolist()
                    ),
                },
                payload={"chunk_id": c.id, **c.model_dump(include=set(PAYLOAD_FIELDS))},
            )
            for c, e in zip(chunks, embeddings, strict=True)
        ]
        step = self.s.upsert_batch_size
        for i in range(0, len(points), step):
            self.client.upsert(self.collection, points=points[i : i + step], wait=True)

    @staticmethod
    def _filter(filters: SearchFilters | None) -> models.Filter | None:
        """Translate domain filters to a Qdrant filter."""
        if filters is None or filters.article_no is None:
            return None
        cond = models.FieldCondition(
            key="article_no", match=models.MatchValue(value=filters.article_no)
        )
        return models.Filter(must=[cond])

    def _query(
        self,
        query: list[float] | models.SparseVector,
        using: str,
        filters: SearchFilters | None,
    ) -> list[SearchHit]:
        """Run one ANN query and map points to SearchHits."""
        res = self.client.query_points(
            self.collection,
            query=query,
            using=using,
            query_filter=self._filter(filters),
            limit=self.s.candidate_k,
            search_params=models.SearchParams(hnsw_ef=self.s.hnsw_ef_search, exact=False),
            with_payload=["chunk_id", "article_no", "article_key", "title", "url", "text"],
        )
        return [
            SearchHit(
                chunk_id=p.payload["chunk_id"],
                article_no=p.payload["article_no"],
                article_key=p.payload["article_key"],
                title=p.payload["title"],
                url=p.payload["url"],
                text=p.payload["text"],
                score=p.score,
            )
            for p in res.points
        ]

    def search_dense(
        self, dense: np.ndarray, top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        """Dense cosine search, deduped by article_key."""
        return dedupe_top_k(self._query(dense.tolist(), DENSE, filters), top_k)

    def search_hybrid(
        self,
        dense: np.ndarray,
        sparse: tuple[np.ndarray, np.ndarray],
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        """Dense + sparse legs fused in our code with RRF (same as the Milvus adapter)."""
        idx, val = sparse
        dense_hits = self._query(dense.tolist(), DENSE, filters)
        sparse_hits = self._query(
            models.SparseVector(indices=idx.tolist(), values=val.tolist()), SPARSE, filters
        )
        return dedupe_top_k(rrf_fuse([dense_hits, sparse_hits], self.s.rrf_k), top_k)

    def count(self) -> int:
        """Exact point count."""
        return self.client.count(self.collection, exact=True).count

    def article_keys(self) -> set[str]:
        """Scroll all points and collect article_key."""
        keys: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=1000, offset=offset, with_payload=["article_key"]
            )
            keys.update(p.payload["article_key"] for p in points)
            if offset is None:
                return keys

    def index_report(self) -> IndexReport:
        """Read per-segment index types from Qdrant telemetry.

        Qdrant falls back to exact search when a segment has a plain (unindexed) vector
        index, or when its vectors are smaller than full_scan_threshold (KB).
        """
        params = self.client.get_collection(self.collection).config.params.vectors[DENSE]
        hnsw = params.hnsw_config
        resp = httpx.get(f"{self.s.qdrant_url}/telemetry", params={"details_level": 4}, timeout=30)
        resp.raise_for_status()
        cols = resp.json()["result"]["collections"]["collections"]
        col = next(c for c in cols if c["id"] == self.collection)
        segments = [s for shard in col["shards"] for s in shard["local"]["segments"]]
        notes: list[str] = []
        ready = True
        used = 0
        for seg in segments:
            points = seg["info"]["num_points"]
            if points == 0:
                continue  # empty appendable segment: nothing to search
            used += 1
            kind = seg["config"]["vector_data"][DENSE]["index"]["type"]
            size_kb = points * self.s.dense_dim * 4 / 1024
            if kind != "hnsw":
                ready = False
                notes.append(f"segment with {points} points has a {kind} index")
            elif size_kb < (hnsw.full_scan_threshold or 0):
                ready = False
                notes.append(f"segment with {points} points is below full_scan_threshold")
        notes.append(f"{used} non-empty segments, each with its own HNSW graph")
        return IndexReport(
            index_type="HNSW" if ready else "mixed",
            hnsw_m=hnsw.m,
            hnsw_ef_construct=hnsw.ef_construct,
            hnsw_ready=ready and used > 0,
            segments=used,
            notes=notes,
        )

    def server_version(self) -> str:
        """Return the Qdrant server version."""
        return self.client.info().version

    def drop(self) -> None:
        """Delete the collection if it exists."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
