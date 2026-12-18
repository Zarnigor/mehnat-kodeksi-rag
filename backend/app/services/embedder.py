"""BGE-M3 dense + sparse embedding with an on-disk cache keyed by chunk id and text hash."""

import hashlib
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.domain.models import Chunk, Embedding

SparseVector = tuple[np.ndarray, np.ndarray]  # (token indices int32, weights float32)


@dataclass(frozen=True)
class EmbedStats:
    """How many chunks were reused from cache vs. freshly embedded."""

    cached: int
    embedded: int
    seconds: float


# An encoder maps texts to (dense matrix, list of sparse vectors).
Encoder = Callable[[Sequence[str]], tuple[np.ndarray, list[SparseVector]]]


def text_hash(text: str) -> str:
    """Return the SHA-256 hex digest of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_token_counter(model_name: str) -> Callable[[str], int]:
    """Return a function counting tokens with the embedding model's own tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def make_bge_m3_encoder(model_name: str, batch_size: int, max_length: int) -> Encoder:
    """Build an encoder backed by FlagEmbedding's BGEM3FlagModel (loaded lazily)."""
    model = None

    def encode(texts: Sequence[str]) -> tuple[np.ndarray, list[SparseVector]]:
        nonlocal model
        if model is None:
            from FlagEmbedding import BGEM3FlagModel

            model = BGEM3FlagModel(model_name, use_fp16=False)
        out = model.encode(
            list(texts),
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        sparse: list[SparseVector] = []
        for weights in out["lexical_weights"]:
            idx = np.array([int(k) for k in weights], dtype=np.int32)
            val = np.array(list(weights.values()), dtype=np.float32)
            sparse.append((idx, val))
        return np.asarray(out["dense_vecs"], dtype=np.float32), sparse

    return encode


class EmbeddingCache:
    """Embeddings stored in one .npz file, keyed by chunk id and validated by text hash."""

    def __init__(self, path: Path, model_name: str) -> None:
        """Create a cache bound to a file path and embedding model name."""
        self.path = path
        self.model_name = model_name

    def load(self) -> dict[str, tuple[str, Embedding]]:
        """Return {chunk id: (text hash, embedding)}; empty if missing or model differs."""
        if not self.path.exists():
            return {}
        with np.load(self.path, allow_pickle=False) as z:
            if str(z["model"]) != self.model_name:
                return {}
            ids, hashes, dense = z["ids"], z["hashes"], z["dense"]
            ptr, s_idx, s_val = z["sparse_indptr"], z["sparse_indices"], z["sparse_values"]
            return {
                str(ids[i]): (
                    str(hashes[i]),
                    Embedding(dense[i], s_idx[ptr[i] : ptr[i + 1]], s_val[ptr[i] : ptr[i + 1]]),
                )
                for i in range(len(ids))
            }

    def save(self, items: Sequence[tuple[str, str, Embedding]]) -> None:
        """Write [(chunk id, text hash, embedding)] atomically (sparse stored CSR-style)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lengths = [len(e.sparse_indices) for _, _, e in items]
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                model=np.array(self.model_name),
                ids=np.array([i for i, _, _ in items]),
                hashes=np.array([h for _, h, _ in items]),
                dense=np.stack([e.dense for _, _, e in items]).astype(np.float32),
                sparse_indptr=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
                sparse_indices=np.concatenate([e.sparse_indices for _, _, e in items]),
                sparse_values=np.concatenate([e.sparse_values for _, _, e in items]),
            )
        tmp.replace(self.path)


def embed_chunks(
    chunks: Sequence[Chunk], cache: EmbeddingCache, encoder: Encoder
) -> tuple[dict[str, Embedding], EmbedStats]:
    """Return embeddings for all chunks, encoding only new or changed ones.

    The cache is rewritten to hold exactly the current chunks (stale entries are dropped).
    """
    start = time.perf_counter()
    cached = cache.load()
    hashes = {c.id: text_hash(c.embed_text) for c in chunks}
    todo = [c for c in chunks if c.id not in cached or cached[c.id][0] != hashes[c.id]]

    fresh: dict[str, Embedding] = {}
    if todo:
        dense, sparse = encoder([c.embed_text for c in todo])
        for c, d, (idx, val) in zip(todo, dense, sparse, strict=True):
            fresh[c.id] = Embedding(d, idx, val)

    result = {c.id: fresh[c.id] if c.id in fresh else cached[c.id][1] for c in chunks}
    if todo or len(cached) != len(chunks):
        cache.save([(c.id, hashes[c.id], result[c.id]) for c in chunks])
    stats = EmbedStats(len(chunks) - len(todo), len(todo), time.perf_counter() - start)
    return result, stats


class QueryEmbedder:
    """Embeds single queries with one shared model; a lock serialises concurrent callers."""

    def __init__(self, encoder: Encoder) -> None:
        """Wrap an encoder (e.g. from make_bge_m3_encoder)."""
        self._encoder = encoder
        self._lock = threading.Lock()

    def embed(self, text: str) -> Embedding:
        """Return the dense + sparse embedding of one query string."""
        with self._lock:
            dense, sparse = self._encoder([text])
        idx, val = sparse[0]
        return Embedding(dense[0], idx, val)
