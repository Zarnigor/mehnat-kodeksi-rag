import pytest

from app.services.rag import NOT_FOUND, build_context, is_not_found, validate_citations
from tests.fakes import make_hit


def test_valid_citation_kept() -> None:
    text, cited = validate_citations("Sinov 3 oy (130-modda).", ["129", "130"])
    assert text == "Sinov 3 oy (130-modda)."
    assert cited == ["130"]


def test_invalid_citation_dropped_with_its_space() -> None:
    text, cited = validate_citations("Sinov 3 oy (999-modda). Boshqa gap.", ["130"])
    assert text == "Sinov 3 oy. Boshqa gap."
    assert cited == []


def test_suffixed_article_is_distinct_from_base_article() -> None:
    text, cited = validate_citations("A (8-1-modda), B (8-modda).", ["8-1"])
    assert text == "A (8-1-modda), B."
    assert cited == ["8-1"]


def test_group_citation_keeps_only_valid_keys() -> None:
    text, cited = validate_citations("Gap (130, 131, 500-modda).", ["130", "500x", "131"])
    assert text == "Gap (130, 131-modda)."
    assert cited == ["130", "131"]


def test_text_without_citations_is_unchanged() -> None:
    assert validate_citations("Oddiy javob.", ["1"]) == ("Oddiy javob.", [])


@pytest.mark.parametrize(
    "answer",
    [
        NOT_FOUND,
        "ma'lumot topilmadi",
        "Ma'lumot topilmadi.",
        " Maʼlumot topilmadi \n",
        "Ma’lumot topilmadi",
    ],
)
def test_not_found_variants(answer: str) -> None:
    assert is_not_found(answer)


def test_not_found_is_exact_sentence_only() -> None:
    assert not is_not_found("Ma'lumot topilmadi, lekin shunday bo'lishi mumkin")
    assert not is_not_found("Sinov muddati 3 oy (130-modda).")


def test_context_header_uses_article_key() -> None:
    ctx = build_context([make_hit("8-1"), make_hit("130")])
    assert ctx.startswith("[8-1-modda] Title 8-1\nText of article 8-1.")
    assert "[130-modda] Title 130" in ctx
