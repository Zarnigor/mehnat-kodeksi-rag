"""Load, validate and chunk the Labor Code articles."""

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from app.domain.models import Article, Chunk, Embedding

if TYPE_CHECKING:
    from app.core.config import Settings
    from app.ports.vector_store import VectorStore

TokenCounter = Callable[[str], int]


class DataValidationError(ValueError):
    """Raised when the source data has duplicate ids/article keys or empty texts."""


# Source ids look like "mk-8" or "mk-8-1" (lex.uz article 8, sub-article 8-1).
_ID_RE = re.compile(r"^[a-z]+-(?P<key>\d+(?:-\d+)*)$")


def parse_article_key(article_id: str, article_no: int) -> str:
    """Extract the article key ("8", "8-1") from a source id and check it against article_no."""
    match = _ID_RE.match(article_id)
    if not match:
        raise DataValidationError(f"cannot parse article key from id {article_id!r}")
    key = match["key"]
    if int(key.split("-")[0]) != article_no:
        raise DataValidationError(f"id {article_id!r} does not match article_no {article_no}")
    return key


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a list of articles."""

    total: int
    duplicate_ids: list[str] = field(default_factory=list)
    duplicate_article_keys: list[str] = field(default_factory=list)
    suffixed_article_keys: list[str] = field(default_factory=list)
    missing_article_nos: list[int] = field(default_factory=list)
    empty_text_ids: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        """Return fatal problems (duplicate ids or article keys, empty texts)."""
        errors = []
        if self.duplicate_ids:
            errors.append(f"duplicate ids: {self.duplicate_ids}")
        if self.duplicate_article_keys:
            errors.append(f"duplicate article keys: {self.duplicate_article_keys}")
        if self.empty_text_ids:
            errors.append(f"empty texts: {self.empty_text_ids}")
        return errors

    def raise_for_errors(self) -> None:
        """Raise DataValidationError if there are fatal problems."""
        if self.errors:
            raise DataValidationError("; ".join(self.errors))


def load_articles(path: Path) -> list[Article]:
    """Read articles from a JSONL file, validating every row and deriving article_key."""
    articles: list[Article] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row["article_key"] = parse_article_key(row.get("id", ""), row.get("article_no"))
                articles.append(Article.model_validate(row))
            except (ValueError, TypeError) as exc:
                raise DataValidationError(f"{path}:{line_no}: {exc}") from exc
    return articles


def validate_articles(articles: Iterable[Article]) -> ValidationReport:
    """Check ids, article keys and texts.

    Duplicate ids, duplicate article keys and empty texts are fatal. Suffixed articles
    (e.g. 8-1) and gaps in the 1..max article_no sequence are only reported.
    """
    items = list(articles)
    id_counts = Counter(a.id for a in items)
    key_counts = Counter(a.article_key for a in items)
    present = {a.article_no for a in items}
    missing = [n for n in range(1, max(present) + 1) if n not in present] if present else []
    return ValidationReport(
        total=len(items),
        duplicate_ids=sorted(i for i, c in id_counts.items() if c > 1),
        duplicate_article_keys=sorted(k for k, c in key_counts.items() if c > 1),
        suffixed_article_keys=[a.article_key for a in items if "-" in a.article_key],
        missing_article_nos=missing,
        empty_text_ids=[a.id for a in items if not a.text.strip()],
    )


def _split_paragraphs(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Greedily pack consecutive paragraphs into parts of at most max_tokens.

    A single paragraph longer than max_tokens is kept whole (never cut mid-paragraph).
    """
    parts: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        tokens = count(para)
        if current and current_tokens + tokens > max_tokens:
            parts.append(current)
            current, current_tokens = [], 0
        current.append(para)
        current_tokens += tokens
    if current:
        parts.append(current)
    return ["\n".join(p) for p in parts]


def chunk_article(article: Article, max_tokens: int, count: TokenCounter) -> list[Chunk]:
    """Return one chunk per article, or one per paragraph group if it exceeds max_tokens."""
    text = article.text.strip()
    parts = [text] if count(text) <= max_tokens else _split_paragraphs(text, max_tokens, count)
    single = len(parts) == 1
    return [
        Chunk(
            id=article.id if single else f"{article.id}#{i}",
            article_no=article.article_no,
            article_key=article.article_key,
            chunk_index=i,
            text=part,
            chapter=article.chapter,
            section=article.section,
            title=article.title,
            url=article.url,
            version_date=article.version_date,
        )
        for i, part in enumerate(parts)
    ]


def chunk_articles(
    articles: Iterable[Article], max_tokens: int, count: TokenCounter
) -> list[Chunk]:
    """Chunk all articles, preserving order."""
    return [c for a in articles for c in chunk_article(a, max_tokens, count)]


class EmbeddingsNotReadyError(RuntimeError):
    """Raised when the embedding cache is missing or out of date for the current chunks."""


def load_prepared(settings: "Settings") -> tuple[list[Chunk], list[Embedding]]:
    """Rebuild chunks from source data and pair them with their cached embeddings.

    Never embeds: if any chunk has no cached embedding with a matching text hash,
    raise and ask for scripts/prepare.py to be run first.
    """
    from app.services.embedder import EmbeddingCache, make_token_counter, text_hash

    articles = load_articles(settings.articles_path)
    validate_articles(articles).raise_for_errors()
    chunks = chunk_articles(
        articles, settings.max_chunk_tokens, make_token_counter(settings.embed_model)
    )
    cached = EmbeddingCache(settings.embeddings_path, settings.embed_model).load()
    stale = [
        c.id for c in chunks if c.id not in cached or cached[c.id][0] != text_hash(c.embed_text)
    ]
    if stale:
        raise EmbeddingsNotReadyError(
            f"{len(stale)} chunks lack up-to-date embeddings (e.g. {stale[:3]}); "
            "run scripts/prepare.py first"
        )
    return chunks, [cached[c.id][1] for c in chunks]


def ingest(store: "VectorStore", chunks: Sequence[Chunk], embeddings: Sequence[Embedding]) -> float:
    """Create the collection if needed and upsert all chunks; return elapsed seconds."""
    start = time.perf_counter()
    store.create_collection()
    store.upsert(chunks, embeddings)
    return time.perf_counter() - start


def wait_until_indexed(store: "VectorStore", timeout_s: float = 300.0) -> tuple[bool, float]:
    """Poll until every row is served through HNSW (see VectorStore.index_report).

    Returns (ready, seconds waited). Needed after ingest: e.g. Milvus serves just-flushed rows
    from segments that are not sealed/indexed yet, and Bounded reads do not wait for them.
    """
    start = time.perf_counter()
    while True:
        if store.index_report().hnsw_ready:
            return True, time.perf_counter() - start
        if time.perf_counter() - start > timeout_s:
            return False, time.perf_counter() - start
        time.sleep(1)
