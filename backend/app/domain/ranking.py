"""Store-independent ranking logic, shared by every adapter so results stay comparable."""

from collections.abc import Sequence

from app.domain.models import SearchHit


def rrf_fuse(rankings: Sequence[Sequence[SearchHit]], k: int) -> list[SearchHit]:
    """Fuse ranked lists with Reciprocal Rank Fusion: score = sum(1 / (k + rank)), rank from 1.

    Ties are broken by first appearance (earlier list, then earlier rank) for determinism.
    """
    scores: dict[str, float] = {}
    first: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.chunk_id, hit)
    order = sorted(first, key=lambda cid: scores[cid], reverse=True)  # stable sort
    return [first[cid].model_copy(update={"score": scores[cid]}) for cid in order]


def dedupe_top_k(hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
    """Keep the best-ranked hit per article_no and return the first top_k."""
    seen: set[int] = set()
    out: list[SearchHit] = []
    for hit in hits:
        if hit.article_no in seen:
            continue
        seen.add(hit.article_no)
        out.append(hit)
        if len(out) == top_k:
            break
    return out
