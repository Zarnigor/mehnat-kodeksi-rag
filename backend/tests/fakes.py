"""Fakes for API tests: an in-memory vector store, a scripted LLM and a counting encoder."""

import threading

import numpy as np

from app.domain.models import SearchFilters, SearchHit
from app.ports.llm import LLMError


def make_hit(key: str, score: float = 0.5, text: str | None = None) -> SearchHit:
    return SearchHit(
        chunk_id=f"mk-{key}",
        article_no=int(key.split("-")[0]),
        article_key=key,
        title=f"Title {key}",
        url=f"https://lex.uz/{key}",
        text=text or f"Text of article {key}.",
        score=score,
    )


class FakeStore:
    """Returns canned hits; records the calls it received."""

    def __init__(self, name: str, hits: list[SearchHit], down: bool = False) -> None:
        self.name = name
        self.hits = hits
        self.down = down
        self.calls: list[tuple[str, int, SearchFilters | None]] = []

    def _check(self) -> None:
        if self.down:
            raise ConnectionError(f"{self.name} is down")

    def create_collection(self) -> None: ...

    def upsert(self, chunks, embeddings) -> None: ...

    def search_dense(self, dense, top_k, filters=None):
        self._check()
        self.calls.append(("dense", top_k, filters))
        return self.hits[:top_k]

    def search_hybrid(self, dense, sparse, top_k, filters=None):
        self._check()
        self.calls.append(("hybrid", top_k, filters))
        return self.hits[:top_k]

    def count(self) -> int:
        self._check()
        return len(self.hits)

    def drop(self) -> None: ...


class FakeLLM:
    """Replies with a scripted answer; can fail, and can force concurrent callers to overlap."""

    model = "fake-model"

    def __init__(self, reply: str = "", error: str | None = None, barrier: int = 0) -> None:
        self.reply = reply
        self.error = error
        self.prompts: list[tuple[str, str]] = []
        self._barrier = threading.Barrier(barrier, timeout=5) if barrier else None

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if self._barrier:
            self._barrier.wait()  # raises BrokenBarrierError unless callers run in parallel
        if self.error:
            raise LLMError(self.error)
        return self.reply


class CountingEncoder:
    """Encoder stub: counts how many texts were embedded."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts.extend(texts)
        n = len(texts)
        return (
            np.ones((n, 4), dtype=np.float32),
            [(np.array([1, 2], dtype=np.int32), np.array([0.5, 0.5], dtype=np.float32))] * n,
        )
