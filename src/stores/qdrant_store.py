"""Qdrant adapter (dense vectors, cosine)."""
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import settings
from src.loader import Article
from src.stores.base import VectorStore

BATCH = 128


class QdrantStore(VectorStore):
    name = "qdrant"

    def __init__(self) -> None:
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = settings.collection

    def create(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def upsert(self, articles: list[Article], vectors: np.ndarray) -> None:
        # Qdrant point ids must be int or UUID, so the article id goes in the payload.
        points = [
            PointStruct(
                id=i,
                vector=vectors[i].tolist(),
                payload={
                    "article_id": a.id,
                    "article_no": a.article_no,
                    "title": a.title,
                    "chapter": a.chapter,
                },
            )
            for i, a in enumerate(articles)
        ]
        for start in range(0, len(points), BATCH):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start:start + BATCH],
                wait=True,
            )

    def search(self, vector: np.ndarray, k: int) -> list[str]:
        res = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            limit=k,
            with_payload=["article_id"],
        )
        return [p.payload["article_id"] for p in res.points]

    def close(self) -> None:
        self.client.close()