from app.domain.models import SearchHit
from app.domain.ranking import dedupe_top_k, rrf_fuse


def hit(cid: str, no: int, score: float = 0.0) -> SearchHit:
    return SearchHit(chunk_id=cid, article_no=no, title="t", url="u", text="x", score=score)


def test_rrf_scores_and_order() -> None:
    fused = rrf_fuse([[hit("a", 1), hit("b", 2)], [hit("b", 2), hit("c", 3)]], k=60)
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == 1 / 61 + 1 / 62
    assert fused[1].score == 1 / 61
    assert fused[2].score == 1 / 62


def test_rrf_tie_broken_by_first_appearance() -> None:
    fused = rrf_fuse([[hit("a", 1)], [hit("b", 2)]], k=60)
    assert [h.chunk_id for h in fused] == ["a", "b"]


def test_dedupe_keeps_best_chunk_per_article() -> None:
    hits = [hit("x#0", 7), hit("y", 8), hit("x#1", 7), hit("z", 9)]
    assert [h.chunk_id for h in dedupe_top_k(hits, 2)] == ["x#0", "y"]
    assert [h.chunk_id for h in dedupe_top_k(hits, 10)] == ["x#0", "y", "z"]
