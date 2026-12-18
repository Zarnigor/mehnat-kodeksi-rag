"""Evaluation helpers: load questions and match search hits by article_key."""

import json
from collections.abc import Sequence
from pathlib import Path

from app.domain.models import EvalQuestion, SearchHit


def load_eval_questions(path: Path) -> list[EvalQuestion]:
    """Read evaluation questions from a JSONL file; fail on duplicate question ids."""
    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                questions.append(EvalQuestion.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return questions


def first_relevant_rank(hits: Sequence[SearchHit], expected_keys: Sequence[str]) -> int | None:
    """Return the 1-based rank of the first hit whose article_key is expected, else None."""
    expected = set(expected_keys)
    for rank, hit in enumerate(hits, start=1):
        if hit.article_key in expected:
            return rank
    return None
