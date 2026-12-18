import json

import pytest

from app.core.config import get_settings
from app.domain.models import SearchHit
from app.services.evaluate import first_relevant_rank, load_eval_questions


def hit(key: str) -> SearchHit:
    return SearchHit(
        chunk_id=f"mk-{key}", article_no=int(key.split("-")[0]), article_key=key,
        title="t", url="u", text="x", score=0.0,
    )  # fmt: skip


def test_eval_matches_by_article_key_not_article_no() -> None:
    hits = [hit("8"), hit("9")]
    assert first_relevant_rank(hits, ["8-1"]) is None
    assert first_relevant_rank([hit("8"), hit("8-1")], ["8-1"]) == 2
    assert first_relevant_rank(hits, ["9", "8"]) == 1


def test_load_eval_questions(tmp_path) -> None:
    path = tmp_path / "q.jsonl"
    rows = [{"id": "q1", "question": "?", "expected_article_keys": ["8-1"]}]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    [q] = load_eval_questions(path)
    assert q.expected_article_keys == ["8-1"]


def test_load_eval_questions_rejects_old_int_field(tmp_path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "q1", "question": "?", "expected_article_nos": [8]}', "utf-8")
    with pytest.raises(ValueError):
        load_eval_questions(path)


def test_repo_template_loads() -> None:
    questions = load_eval_questions(get_settings().eval_questions_path)
    assert all(q.expected_article_keys for q in questions)
