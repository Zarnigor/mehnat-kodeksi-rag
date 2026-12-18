"""Domain models shared by ingestion, embedding and (later) the vector stores."""

from pydantic import BaseModel, ConfigDict, Field


class Article(BaseModel):
    """One article of the Labor Code as stored in the source JSONL."""

    model_config = ConfigDict(frozen=True)

    id: str
    code: str
    section: str
    chapter: str
    article_no: int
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
