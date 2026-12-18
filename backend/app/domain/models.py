"""Domain models shared by ingestion, embedding and (later) the vector stores."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Article(BaseModel):
    """One article of the Labor Code as stored in the source JSONL."""

    model_config = ConfigDict(frozen=True)

    id: str
    code: str
    section: str
    chapter: str
    article_no: int
    article_key: str = Field(
        description="Article number as written in the source, incl. suffix: '8', '8-1'."
    )
    title: str
    text: str
    url: str
    lang: str
    version_date: str


class Chunk(BaseModel):
    """A retrievable unit: a whole article, or one part of a long article."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Article id, or '<article id>#<n>' for split articles.")
    article_no: int
    article_key: str
    chunk_index: int = 0
    text: str
    # Payload fields shared by both vector stores.
    chapter: str
    section: str
    title: str
    url: str
    version_date: str

    @property
    def embed_text(self) -> str:
        """Return the exact string that is embedded (title + text)."""
        return f"{self.title}\n{self.text}"


class SearchHit(BaseModel):
    """One search result returned by a vector store."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    article_no: int
    article_key: str
    title: str
    url: str
    text: str
    score: float


@dataclass(frozen=True)
class Embedding:
    """Dense (1024-d) and sparse (token id -> weight) representation of one text."""

    dense: np.ndarray
    sparse_indices: np.ndarray
    sparse_values: np.ndarray


class EvalQuestion(BaseModel):
    """One evaluation question with the article keys that answer it."""

    model_config = ConfigDict(frozen=True)

    id: str
    type: Literal["baseline", "hard"]
    trick: str | None = None
    question: str
    expected_article_keys: list[str] = Field(min_length=1)


class SearchFilters(BaseModel):
    """Optional scalar filters applied inside the vector search (same in both DBs)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    article_no: int | None = None


class Source(BaseModel):
    """A retrieved article returned to the client as a citation source."""

    article_no: int
    article_key: str
    title: str
    url: str
    score: float
    cited: bool = Field(description="True if the answer cites this article's article_key.")


class Latency(BaseModel):
    """Per-request timings in milliseconds. `embed` is shared by both DBs in a comparison."""

    embed: float
    retrieval: float
    llm: float
    total: float


class AskError(BaseModel):
    """A per-DB failure reported inside a comparison instead of failing the whole request."""

    error: str


class AskResult(BaseModel):
    """Answer to a question plus the sources it may cite."""

    answer: str
    sources: list[Source]
    latency_ms: Latency


@dataclass(frozen=True)
class IndexReport:
    """What a store reports about its dense index, used by the evaluation fairness checks."""

    index_type: str
    hnsw_m: int
    hnsw_ef_construct: int
    # True only if every non-empty segment searches the dense vectors through HNSW.
    hnsw_ready: bool
    segments: int
    notes: list[str] = field(default_factory=list)
