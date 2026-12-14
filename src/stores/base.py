"""Common interface every vector DB adapter implements."""
from abc import ABC, abstractmethod

import numpy as np

from src.loader import Article


class VectorStore(ABC):
    name: str

    @abstractmethod
    def create(self, dim: int) -> None:
        """Drop the collection if it exists, then create it fresh."""

    @abstractmethod
    def upsert(self, articles: list[Article], vectors: np.ndarray) -> None:
        """Insert all articles with their vectors (vectors[i] belongs to articles[i])."""

    @abstractmethod
    def search(self, vector: np.ndarray, k: int) -> list[str]:
        """Return the top-k article ids (e.g. 'mk-130'), best first."""

    def close(self) -> None:
        """Release connections. Optional."""