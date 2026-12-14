"""Load articles and evaluation questions from JSONL files."""
import json
from dataclasses import dataclass
from pathlib import Path

ARTICLE_FIELDS = {
    "id", "code", "section", "chapter", "article_no",
    "title", "text", "url", "lang", "version_date",
}


@dataclass(frozen=True)
class Article:
    id: str
    code: str
    section: str
    chapter: str
    article_no: int
    title: str
    text: str
    url: str
    lang: str
    version_date: str

    def embed_text(self) -> str:
        """Text sent to the embedding model: title gives context to short articles."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Question:
    q_id: int
    type: str  # "baseline" | "hard"
    question: str
    expected_ids: list[str]
    trick: str | None = None


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSONL (one object per line) or a plain JSON array file."""
    with path.open(encoding="utf-8") as f:
        first = f.read(1)
        while first.isspace():
            first = f.read(1)
    if first == "[":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON array ({exc})") from exc
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON array")
        return data

    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows


def load_articles(path: Path) -> list[Article]:
    articles = []
    for row in _read_jsonl(path):
        missing = ARTICLE_FIELDS - row.keys()
        if missing:
            raise ValueError(f"article {row.get('id')}: missing fields {sorted(missing)}")
        articles.append(Article(**{k: row[k] for k in ARTICLE_FIELDS}))

    ids = [a.id for a in articles]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate article ids: {dupes}")
    return articles


def load_questions(path: Path, valid_ids: set[str] | None = None) -> list[Question]:
    questions = []
    for row in _read_jsonl(path):
        q = Question(
            q_id=row["q_id"],
            type=row["type"],
            question=row["question"],
            expected_ids=row["expected_ids"],
            trick=row.get("trick"),
        )
        if valid_ids is not None:
            unknown = [i for i in q.expected_ids if i not in valid_ids]
            if unknown:
                raise ValueError(f"question {q.q_id}: unknown expected_ids {unknown}")
        questions.append(q)
    return questions