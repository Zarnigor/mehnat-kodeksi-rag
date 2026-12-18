"""Milvus implementation of the VectorStore port."""

from collections.abc import Sequence

import numpy as np
from pymilvus import DataType, MilvusClient, connections, utility
from pymilvus.grpc_gen.common_pb2 import SegmentState

from app.core.config import Settings
from app.domain.models import Chunk, Embedding, IndexReport, SearchFilters, SearchHit
from app.domain.ranking import dedupe_top_k, rrf_fuse

DENSE = "dense"
SPARSE = "sparse"
OUTPUT_FIELDS = ["article_no", "article_key", "title", "url", "text"]
# Read consistency for searches. "Strong" waits for a timestamp sync on every call.
SEARCH_CONSISTENCY = "Strong"


class MilvusStore:
    """Dense + sparse vector fields in one Milvus collection."""

    name = "milvus"

    def __init__(self, settings: Settings, collection: str | None = None) -> None:
        """Connect to Milvus using the shared settings."""
        self.s = settings
        self.collection = collection or settings.collection_name
        self.client = MilvusClient(uri=settings.milvus_uri, timeout=60)

    def create_collection(self) -> None:
        """Create schema, HNSW (dense), inverted (sparse + article_no) indexes, then load."""
        if not self.client.has_collection(self.collection):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("article_no", DataType.INT64)
            schema.add_field("article_key", DataType.VARCHAR, max_length=32)
            schema.add_field("chapter", DataType.VARCHAR, max_length=2048)
            schema.add_field("section", DataType.VARCHAR, max_length=2048)
            schema.add_field("title", DataType.VARCHAR, max_length=2048)
            schema.add_field("url", DataType.VARCHAR, max_length=1024)
            schema.add_field("version_date", DataType.VARCHAR, max_length=32)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            schema.add_field(DENSE, DataType.FLOAT_VECTOR, dim=self.s.dense_dim)
            schema.add_field(SPARSE, DataType.SPARSE_FLOAT_VECTOR)

            index = self.client.prepare_index_params()
            index.add_index(
                DENSE,
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": self.s.hnsw_m, "efConstruction": self.s.hnsw_ef_construct},
            )
            # IP on raw BGE-M3 lexical weights = the same dot product Qdrant uses for sparse.
            index.add_index(
                SPARSE,
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.0},
            )
            index.add_index("article_no", index_type="INVERTED")
            self.client.create_collection(self.collection, schema=schema, index_params=index)
        self.client.load_collection(self.collection)

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Embedding]) -> None:
        """Upsert rows in batches, then flush so data is sealed and indexed."""
        rows = [
            {
                "chunk_id": c.id,
                "article_no": c.article_no,
                "article_key": c.article_key,
                "chapter": c.chapter,
                "section": c.section,
                "title": c.title,
                "url": c.url,
                "version_date": c.version_date,
                "text": c.text,
                DENSE: e.dense.tolist(),
                SPARSE: dict(zip(e.sparse_indices.tolist(), e.sparse_values.tolist(), strict=True)),
            }
            for c, e in zip(chunks, embeddings, strict=True)
        ]
        step = self.s.upsert_batch_size
        for i in range(0, len(rows), step):
            self.client.upsert(self.collection, data=rows[i : i + step])
        self.client.flush(self.collection)

    @staticmethod
    def _filter(filters: SearchFilters | None) -> str:
        """Translate domain filters to a Milvus boolean expression (ints only: no injection)."""
        if filters is None or filters.article_no is None:
            return ""
        return f"article_no == {int(filters.article_no)}"

    def _search(
        self,
        query: list[float] | dict[int, float],
        field: str,
        filters: SearchFilters | None,
    ) -> list[SearchHit]:
        """Run one ANN search and map results to SearchHits."""
        params = (
            {"metric_type": "COSINE", "params": {"ef": self.s.hnsw_ef_search}}
            if field == DENSE
            else {"metric_type": "IP", "params": {"drop_ratio_search": 0.0}}
        )
        res = self.client.search(
            self.collection,
            data=[query],
            anns_field=field,
            filter=self._filter(filters),
            limit=self.s.candidate_k,
            search_params=params,
            output_fields=OUTPUT_FIELDS,
            consistency_level=SEARCH_CONSISTENCY,
        )
        return [
            SearchHit(
                chunk_id=h["chunk_id"],  # pymilvus 2.5 keys the pk by field name, not "id"
                article_no=h["entity"]["article_no"],
                article_key=h["entity"]["article_key"],
                title=h["entity"]["title"],
                url=h["entity"]["url"],
                text=h["entity"]["text"],
                score=h["distance"],
            )
            for h in res[0]
        ]

    def search_dense(
        self, dense: np.ndarray, top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        """Dense cosine search, deduped by article_key."""
        return dedupe_top_k(self._search(dense.tolist(), DENSE, filters), top_k)

    def search_hybrid(
        self,
        dense: np.ndarray,
        sparse: tuple[np.ndarray, np.ndarray],
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        """Dense + sparse legs fused in our code with RRF (same as the Qdrant adapter)."""
        idx, val = sparse
        dense_hits = self._search(dense.tolist(), DENSE, filters)
        sparse_hits = self._search(
            dict(zip(idx.tolist(), val.tolist(), strict=True)), SPARSE, filters
        )
        return dedupe_top_k(rrf_fuse([dense_hits, sparse_hits], self.s.rrf_k), top_k)

    def count(self) -> int:
        """Exact row count (strong consistency, excludes overwritten rows)."""
        res = self.client.query(
            self.collection, output_fields=["count(*)"], consistency_level="Strong"
        )
        return int(res[0]["count(*)"])

    def article_keys(self) -> set[str]:
        """Iterate all rows and collect article_key."""
        it = self.client.query_iterator(
            self.collection, batch_size=1000, output_fields=["article_key"]
        )
        keys: set[str] = set()
        try:
            while batch := it.next():
                keys.update(r["article_key"] for r in batch)
        finally:
            it.close()
        return keys

    def index_report(self) -> IndexReport:
        """Read the dense index state and the loaded segments.

        HNSW serves only sealed segments; growing segments are searched by brute force,
        so every loaded segment must be sealed and every row indexed.
        """
        idx = self.client.describe_index(self.collection, DENSE)
        alias = f"eval-{id(self)}"
        connections.connect(alias=alias, uri=self.s.milvus_uri)
        try:
            segments = utility.get_query_segment_info(self.collection, using=alias)
        finally:
            connections.disconnect(alias)
        not_sealed = [s for s in segments if SegmentState.Name(s.state) != "Sealed"]
        sealed_rows = sum(s.num_rows for s in segments if s not in not_sealed)
        rows = self.count()
        notes = [
            f"indexed_rows={idx['indexed_rows']} total_rows={idx['total_rows']} "
            f"state={idx['state']}",
            f"{len(segments)} loaded segments ({len(not_sealed)} not sealed), "
            f"{sealed_rows} of {rows} rows in sealed segments",
        ]
        ready = (
            idx["index_type"] == "HNSW"
            and idx["state"] == "Finished"
            and int(idx["indexed_rows"]) == int(idx["total_rows"]) > 0
            # Every row must be served from a sealed (HNSW-indexed) segment; an empty segment
            # list (e.g. mid hand-off after flush) is not proof of anything.
            and len(segments) > 0
            and not not_sealed
            and sealed_rows == rows
        )
        return IndexReport(
            index_type=idx["index_type"],
            hnsw_m=int(idx["M"]),
            hnsw_ef_construct=int(idx["efConstruction"]),
            hnsw_ready=ready,
            segments=len(segments),
            notes=notes,
        )

    def server_version(self) -> str:
        """Return the Milvus server version."""
        return self.client.get_server_version()

    def drop(self) -> None:
        """Delete the collection if it exists."""
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
