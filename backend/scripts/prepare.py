"""Load, validate and chunk the Labor Code, embed all chunks (cached), print a report."""

import sys

from app.core.config import get_settings
from app.services.embedder import (
    EmbeddingCache,
    embed_chunks,
    make_bge_m3_encoder,
    make_token_counter,
)
from app.services.ingest import (
    DataValidationError,
    chunk_articles,
    load_articles,
    validate_articles,
)


def main() -> int:
    """Run the Phase 2 pipeline and return a process exit code."""
    s = get_settings()
    articles = load_articles(s.articles_path)
    report = validate_articles(articles)

    print(f"Articles:               {report.total}")
    print(f"Duplicate ids:          {report.duplicate_ids or 'none'}")
    print(f"Duplicate article_keys: {report.duplicate_article_keys or 'none'}")
    print(f"Suffixed articles:      {report.suffixed_article_keys or 'none'}")
    print(f"Missing article_nos:    {report.missing_article_nos or 'none'}")
    print(f"Empty texts:            {report.empty_text_ids or 'none'}")
    try:
        report.raise_for_errors()
    except DataValidationError as exc:
        print(f"FAILED: {exc}")
        return 1

    count = make_token_counter(s.embed_model)
    chunks = chunk_articles(articles, s.max_chunk_tokens, count)
    split = sorted({c.article_key for c in chunks if c.chunk_index > 0})
    max_tokens = max(count(c.text) for c in chunks)
    print(f"Chunks:                 {len(chunks)} (split articles: {len(split)} {split or ''})")
    print(f"Max chunk tokens:       {max_tokens}")

    cache = EmbeddingCache(s.embeddings_path, s.embed_model)
    encoder = make_bge_m3_encoder(s.embed_model, s.embed_batch_size, s.embed_max_length)
    _, stats = embed_chunks(chunks, cache, encoder)
    print(f"Embeddings:             cached={stats.cached} embedded={stats.embedded}")
    print(f"Embed time:             {stats.seconds:.1f} s")
    print(f"Cache file:             {s.embeddings_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
