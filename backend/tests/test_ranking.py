from app.domain.models import SearchHit
from app.domain.ranking import dedupe_top_k, rrf_fuse


def hit(cid: str, key: str, score: float = 0.0) -> SearchHit:
    no = int(key.split("-")[0])
    return SearchHit(
        chunk_id=cid, article_no=no, article_key=key, title="t", url="u", text="x", score=score
    )


def test_rrf_scores_and_order() -> None:
    fused = rrf_fuse([[hit("a", "1"), hit("b", "2")], [hit("b", "2"), hit("c", "3")]], k=60)
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == 1 / 61 + 1 / 62
    assert fused[1].score == 1 / 61
    assert fused[2].score == 1 / 62


def test_rrf_tie_broken_by_first_appearance() -> None:
    fused = rrf_fuse([[hit("a", "1")], [hit("b", "2")]], k=60)
    assert [h.chunk_id for h in fused] == ["a", "b"]


def test_rrf_fuses_chunks_of_same_article_by_article_key() -> None:
    # Dense leg ranks chunk #0 first, sparse leg ranks chunk #1 first: one article, both legs.
    dense = [hit("x#0", "7"), hit("x#1", "7"), hit("y", "8")]
    sparse = [hit("x#1", "7"), hit("y", "8")]
    fused = rrf_fuse([dense, sparse], k=60)
    assert [h.article_key for h in fused] == ["7", "8"]
    assert fused[0].chunk_id == "x#0"
    assert fused[0].score == 1 / 61 + 1 / 61
    assert fused[1].score == 1 / 62 + 1 / 62


def test_dedupe_keeps_best_chunk_per_article() -> None:
    hits = [hit("x#0", "7"), hit("y", "8"), hit("x#1", "7"), hit("z", "9")]
    assert [h.chunk_id for h in dedupe_top_k(hits, 2)] == ["x#0", "y"]
    assert [h.chunk_id for h in dedupe_top_k(hits, 10)] == ["x#0", "y", "z"]


def test_article_8_and_8_1_stay_separate() -> None:
    hits = [hit("mk-8", "8"), hit("mk-8-1", "8-1"), hit("mk-9", "9")]
    assert [h.article_key for h in dedupe_top_k(hits, 5)] == ["8", "8-1", "9"]
    fused = rrf_fuse([hits, list(reversed(hits))], k=60)
    assert {h.article_key for h in fused} == {"8", "8-1", "9"}
