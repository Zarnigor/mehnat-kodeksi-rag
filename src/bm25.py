"""Keyword (BM25) baseline. Deliberately simple: lowercase + word tokens, no stemming."""
import re

from rank_bm25 import BM25Okapi

from src.loader import Article

# The lex.uz text uses modifier apostrophes (ʻ ʼ) while people type ' or ’.
# Normalize them all, otherwise "bo'ladi" never matches "boʻladi" (unfair to BM25).
_APOS = re.compile(r"[ʻʼ’‘`´]")
_TOKEN = re.compile(r"[\w']+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(_APOS.sub("'", text.lower()))


class BM25Baseline:
    name = "bm25"

    def __init__(self, articles: list[Article]) -> None:
        self.ids = [a.id for a in articles]
        self.index = BM25Okapi([tokenize(a.embed_text()) for a in articles])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.index.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in top]