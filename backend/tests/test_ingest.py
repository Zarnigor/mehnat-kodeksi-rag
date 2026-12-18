import pytest

from app.domain.models import Article
from app.services.ingest import (
    DataValidationError,
    chunk_article,
    chunk_articles,
    load_articles,
    validate_articles,
)


def count(text: str) -> int:
    """Count whitespace-separated words as tokens."""
    return len(text.split())


def make(id_: str, no: int, text: str = "some text") -> Article:
    return Article(
        id=id_, code="MK", section="S", chapter="C", article_no=no, title="T",
        text=text, url="u", lang="uz", version_date="2026-01-01",
    )  # fmt: skip


def test_validator_clean_data() -> None:
    report = validate_articles([make("a", 1), make("b", 2)])
    assert report.total == 2
    assert not report.errors
    assert report.missing_article_nos == []


def test_validator_reports_missing_numbers() -> None:
    report = validate_articles([make("a", 1), make("b", 4)])
    assert report.missing_article_nos == [2, 3]
    assert not report.errors


def test_validator_duplicate_article_no_is_warning_only() -> None:
    report = validate_articles([make("a", 1), make("a-1", 1)])
    assert report.duplicate_article_nos == [1]
    report.raise_for_errors()


def test_validator_fails_on_duplicate_ids() -> None:
    with pytest.raises(DataValidationError, match="duplicate ids"):
        validate_articles([make("a", 1), make("a", 2)]).raise_for_errors()


def test_validator_fails_on_empty_text() -> None:
    with pytest.raises(DataValidationError, match="empty texts"):
        validate_articles([make("a", 1, "  \n ")]).raise_for_errors()


def test_load_articles_rejects_bad_row(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_articles(path)


def test_short_article_is_single_chunk_with_article_id() -> None:
    chunks = chunk_article(make("mk-5", 5, "one two three"), 10, count)
    assert [c.id for c in chunks] == ["mk-5"]
    assert chunks[0].article_no == 5


def test_long_article_split_by_paragraph_keeps_article_no() -> None:
    text = "a b c\nd e f\ng h i\nj k l"
    chunks = chunk_article(make("mk-7", 7, text), 6, count)
    assert [c.id for c in chunks] == ["mk-7#0", "mk-7#1"]
    assert [c.text for c in chunks] == ["a b c\nd e f", "g h i\nj k l"]
    assert {c.article_no for c in chunks} == {7}
    assert all(count(c.text) <= 6 for c in chunks)


def test_oversized_paragraph_is_not_cut() -> None:
    chunks = chunk_article(make("mk-9", 9, "a b c d e f g h\nx"), 3, count)
    assert chunks[0].text == "a b c d e f g h"
    assert chunks[1].text == "x"


def test_chunk_payload_fields_copied() -> None:
    chunk = chunk_articles([make("a", 1)], 100, count)[0]
    assert (chunk.chapter, chunk.section, chunk.title, chunk.url, chunk.version_date) == (
        "C", "S", "T", "u", "2026-01-01",
    )  # fmt: skip
