import numpy as np

from app.domain.models import Chunk
from app.services.embedder import EmbeddingCache, embed_chunks


def chunk(id_: str, text: str) -> Chunk:
    return Chunk(
        id=id_, article_no=1, article_key="1", text=text, chapter="C", section="S",
        title="T", url="u", version_date="2026-01-01",
    )  # fmt: skip


class FakeEncoder:
    """Deterministic encoder that records every text it is asked to embed."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, texts):
        self.seen.extend(texts)
        dense = np.array([[len(t), 1.0] for t in texts], dtype=np.float32)
        sparse = [
            (np.arange(len(t) % 3, dtype=np.int32), np.ones(len(t) % 3, dtype=np.float32))
            for t in texts
        ]
        return dense, sparse


def test_rerun_does_not_reembed_unchanged_chunks(tmp_path) -> None:
    cache = EmbeddingCache(tmp_path / "e.npz", "m")
    enc = FakeEncoder()
    chunks = [chunk("a", "aaa"), chunk("b", "bbbb")]

    first, s1 = embed_chunks(chunks, cache, enc)
    second, s2 = embed_chunks(chunks, cache, enc)

    assert (s1.embedded, s1.cached) == (2, 0)
    assert (s2.embedded, s2.cached) == (0, 2)
    assert len(enc.seen) == 2
    assert np.array_equal(first["b"].dense, second["b"].dense)
    assert np.array_equal(first["a"].sparse_indices, second["a"].sparse_indices)


def test_only_changed_chunk_is_reembedded(tmp_path) -> None:
    cache = EmbeddingCache(tmp_path / "e.npz", "m")
    enc = FakeEncoder()
    embed_chunks([chunk("a", "aaa"), chunk("b", "bbb")], cache, enc)
    enc.seen.clear()

    _, stats = embed_chunks([chunk("a", "aaa"), chunk("b", "changed")], cache, enc)

    assert (stats.embedded, stats.cached) == (1, 1)
    assert enc.seen == ["T\nchanged"]


def test_model_change_invalidates_cache(tmp_path) -> None:
    enc = FakeEncoder()
    embed_chunks([chunk("a", "x")], EmbeddingCache(tmp_path / "e.npz", "m1"), enc)
    _, stats = embed_chunks([chunk("a", "x")], EmbeddingCache(tmp_path / "e.npz", "m2"), enc)
    assert stats.embedded == 1
