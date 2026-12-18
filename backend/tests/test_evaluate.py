import json

import pytest

from app.core.config import get_settings
from app.domain.models import EvalQuestion
from app.services.evaluate import (
    dedupe_keys,
    first_relevant_rank,
    group_scores,
    load_eval_questions,
    percentile,
    recall_at_k,
    reciprocal_rank,
    score_question,
    validate_eval_questions,
)

# ---- recall@k -------------------------------------------------------------------------


def test_recall_hit_at_rank_1() -> None:
    assert recall_at_k(["130", "129"], ["130"], 1) == 1.0
    assert recall_at_k(["130", "129"], ["130"], 5) == 1.0


def test_recall_hit_at_rank_3_counts_for_5_not_1() -> None:
    ranked = ["1", "2", "130", "4", "5"]
    assert recall_at_k(ranked, ["130"], 1) == 0.0
    assert recall_at_k(ranked, ["130"], 5) == 1.0


def test_recall_no_hit() -> None:
    assert recall_at_k(["1", "2", "3", "4", "5", "130"], ["130"], 5) == 0.0
    assert recall_at_k([], ["130"], 5) == 0.0


def test_recall_multiple_expected_any_counts() -> None:
    # Expected 129 or 130; 129 at rank 2 is enough.
    assert recall_at_k(["7", "129", "130"], ["130", "129"], 1) == 0.0
    assert recall_at_k(["7", "129", "130"], ["130", "129"], 5) == 1.0


def test_duplicate_chunks_of_one_article_take_one_rank() -> None:
    # Two chunks of article 7 must not push 130 out of the top 2.
    ranked = ["7", "7", "130"]
    assert dedupe_keys(ranked) == ["7", "130"]
    assert recall_at_k(ranked, ["130"], 2) == 1.0
    assert reciprocal_rank(ranked, ["130"]) == pytest.approx(1 / 2)


def test_8_and_8_1_are_different_articles() -> None:
    assert recall_at_k(["8", "9"], ["8-1"], 5) == 0.0
    assert reciprocal_rank(["8", "9"], ["8-1"]) == 0.0
    assert recall_at_k(["8", "8-1"], ["8-1"], 1) == 0.0
    assert reciprocal_rank(["8", "8-1"], ["8-1"]) == pytest.approx(1 / 2)
    assert dedupe_keys(["8", "8-1", "8"]) == ["8", "8-1"]


# ---- MRR ------------------------------------------------------------------------------


def test_reciprocal_rank_hand_examples() -> None:
    assert reciprocal_rank(["130"], ["130"]) == 1.0
    assert reciprocal_rank(["1", "2", "3", "130"], ["130"]) == pytest.approx(0.25)
    assert reciprocal_rank(["1", "129", "130"], ["130", "129"]) == pytest.approx(0.5)


def test_reciprocal_rank_zero_beyond_cutoff() -> None:
    ranked = [str(i) for i in range(1, 11)] + ["130"]  # 130 at rank 11
    assert reciprocal_rank(ranked, ["130"]) == 0.0
    assert reciprocal_rank(ranked[:9] + ["130"], ["130"]) == pytest.approx(0.1)  # rank 10
    assert reciprocal_rank(["1", "2", "130"], ["130"], cutoff=2) == 0.0


def test_mrr_over_questions_hand_calculated() -> None:
    # Ranks 1, 2, none, 4 -> (1 + 0.5 + 0 + 0.25) / 4 = 0.4375
    rows = [
        {"db": "q", "mode": "d", "type": "baseline", "trick": None,
         **score_question(r, ["x"], 10)}
        for r in (["x"], ["a", "x"], ["a", "b"], ["a", "b", "c", "x"])
    ]  # fmt: skip
    g = group_scores(rows, "type")[("q", "d", "baseline")]
    assert g["n"] == 4
    assert g["mrr"] == pytest.approx(0.4375)
    assert g["recall@5"] == pytest.approx(0.75)


def test_first_relevant_rank_uses_deduped_rank() -> None:
    assert first_relevant_rank(["5", "5", "5", "6"], ["6"]) == 2
    assert first_relevant_rank(["5"], ["6"]) is None


def test_group_scores_by_trick_maps_none() -> None:
    rows = [
        {
            "db": "q",
            "mode": "d",
            "type": "hard",
            "trick": "typos",
            **score_question(["x"], ["x"], 10),
        },
        {
            "db": "q",
            "mode": "d",
            "type": "baseline",
            "trick": None,
            **score_question([], ["x"], 10),
        },
    ]
    g = group_scores(rows, "trick")
    assert g[("q", "d", "typos")]["recall@5"] == 1.0
    assert g[("q", "d", "none")]["mrr"] == 0.0


def test_percentile_linear() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


# ---- question loading/validation -------------------------------------------------------


def q(id_: str, keys: list[str]) -> EvalQuestion:
    return EvalQuestion(id=id_, type="baseline", question="?", expected_article_keys=keys)


def test_validation_reports_duplicates_unknown_keys_and_too_few() -> None:
    problems = validate_eval_questions([q("a", ["1"]), q("a", ["8-2"])], {"1", "8-1"}, 15)
    assert any("row 2 (id=a): duplicate id" in p for p in problems)
    assert any("row 2 (id=a): unknown expected_article_keys ['8-2']" in p for p in problems)
    assert any("only 2 questions" in p for p in problems)


def test_validation_passes_clean_set() -> None:
    qs = [q(f"q{i}", ["1"]) for i in range(15)]
    assert validate_eval_questions(qs, {"1"}, 15) == []


def test_load_eval_questions(tmp_path) -> None:
    path = tmp_path / "q.jsonl"
    rows = [{"id": "q1", "type": "hard", "trick": "typos", "question": "?",
             "expected_article_keys": ["8-1"]}]  # fmt: skip
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    [loaded] = load_eval_questions(path)
    assert (loaded.type, loaded.trick, loaded.expected_article_keys) == ("hard", "typos", ["8-1"])


def test_load_eval_questions_rejects_old_int_field(tmp_path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "q1", "type": "hard", "question": "?", "expected_article_nos": [8]}')
    with pytest.raises(ValueError):
        load_eval_questions(path)


def test_repo_questions_load() -> None:
    questions = load_eval_questions(get_settings().eval_questions_path)
    assert all(q.expected_article_keys for q in questions)
