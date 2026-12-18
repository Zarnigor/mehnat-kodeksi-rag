"""Store-independent ranking logic, shared by every adapter so results stay comparable."""

from collections.abc import Sequence

from app.domain.models import SearchHit


def dedupe_top_k(hits: Sequence[SearchHit], top_k: int | None = None) -> list[SearchHit]:
    """Keep the best-ranked hit per article_key and return the first top_k (all if None)."""
    seen: set[str] = set()
    out: list[SearchHit] = []
    for hit in hits:
        if hit.article_key in seen:
            continue
        seen.add(hit.article_key)
        out.append(hit)
        if len(out) == top_k:
            break
    return out


def rrf_fuse(rankings: Sequence[Sequence[SearchHit]], k: int) -> list[SearchHit]:
    """Fuse ranked lists at article level with Reciprocal Rank Fusion.

    Each list is first deduped by article_key (best chunk per article), then
    score = sum(1 / (k + rank)), rank from 1. The hit kept for an article is its first
    appearance; ties are broken by first appearance (earlier list, then earlier rank).
    """
    scores: dict[str, float] = {}
    first: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(dedupe_top_k(ranking), start=1):
            scores[hit.article_key] = scores.get(hit.article_key, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.article_key, hit)
    order = sorted(first, key=lambda key: scores[key], reverse=True)  # stable sort
    return [first[key].model_copy(update={"score": scores[key]}) for key in order]
