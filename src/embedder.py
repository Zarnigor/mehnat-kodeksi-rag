"""Embedding with on-disk cache, so every DB is tested with identical vectors."""
import hashlib
import logging

import numpy as np

from src.config import settings

log = logging.getLogger(__name__)

_model = None


def _get_model():
    """Lazy-load the model (heavy import, ~2 GB of weights)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model %s", settings.embed_model)
        _model = SentenceTransformer(settings.embed_model)
        _model.max_seq_length = settings.max_seq_length
    return _model


def _cache_path(texts: list[str], kind: str):
    digest = hashlib.sha256()
    digest.update(settings.embed_model.encode())
    digest.update(str(settings.max_seq_length).encode())
    for t in texts:
        digest.update(t.encode())
        digest.update(b"\x00")
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return settings.cache_dir / f"{kind}_{digest.hexdigest()[:16]}.npy"


def embed(texts: list[str], kind: str = "docs") -> np.ndarray:
    """Return L2-normalized float32 vectors, shape (len(texts), dim).

    Cached on disk. The cache key includes model name, max_seq_length and the
    texts, so changing any of them triggers a re-embed.
    """
    path = _cache_path(texts, kind)
    if path.exists():
        log.info("Embedding cache hit: %s", path.name)
        return np.load(path)

    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=settings.embed_batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.save(path, vectors)
    log.info("Saved %s %s", path.name, vectors.shape)
    return vectors


def embed_query(text: str) -> np.ndarray:
    """Single query vector. Not cached; cheap compared with indexing."""
    return embed_queries([text])[0]


def embed_queries(texts: list[str]) -> np.ndarray:
    return embed(texts, kind="queries")