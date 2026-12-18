"""Evaluation: question loading/validation, retrieval metrics, aggregation and the report.

Everything here is pure (no DB or network access) so it can be unit-tested; the benchmark
loop that talks to the databases lives in scripts/evaluate.py.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.domain.models import EvalQuestion, SearchHit

MRR_CUTOFF = 10
MIN_QUESTIONS = 15

# ---------------------------------------------------------------- questions


def load_eval_questions(path: Path) -> list[EvalQuestion]:
    """Read evaluation questions from a JSONL file (schema errors raise with the line number)."""
    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                questions.append(EvalQuestion.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return questions


def validate_eval_questions(
    questions: Sequence[EvalQuestion], known_keys: set[str], min_count: int = MIN_QUESTIONS
) -> list[str]:
    """Return a list of problems (empty if valid): duplicate ids, unknown keys, too few rows."""
    problems: list[str] = []
    seen: dict[str, int] = {}
    for row, q in enumerate(questions, start=1):
        if q.id in seen:
            problems.append(f"row {row} (id={q.id}): duplicate id, first used in row {seen[q.id]}")
        seen.setdefault(q.id, row)
        unknown = [k for k in q.expected_article_keys if k not in known_keys]
        if unknown:
            problems.append(f"row {row} (id={q.id}): unknown expected_article_keys {unknown}")
    if len(questions) < min_count:
        problems.append(f"only {len(questions)} questions, at least {min_count} required")
    return problems


# ---------------------------------------------------------------- metrics


def dedupe_keys(keys: Iterable[str]) -> list[str]:
    """Keep the first occurrence of each article key, preserving rank order."""
    seen: set[str] = set()
    return [k for k in keys if not (k in seen or seen.add(k))]


def first_relevant_rank(ranked_keys: Sequence[str], expected: Iterable[str]) -> int | None:
    """Return the 1-based rank (after dedupe) of the first expected key, else None."""
    wanted = set(expected)
    for rank, key in enumerate(dedupe_keys(ranked_keys), start=1):
        if key in wanted:
            return rank
    return None


def recall_at_k(ranked_keys: Sequence[str], expected: Iterable[str], k: int) -> float:
    """Return 1.0 if any expected key is in the deduped top k, else 0.0."""
    rank = first_relevant_rank(ranked_keys, expected)
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(
    ranked_keys: Sequence[str], expected: Iterable[str], cutoff: int = MRR_CUTOFF
) -> float:
    """Return 1/rank of the first expected key (deduped), 0.0 if not within the cutoff."""
    rank = first_relevant_rank(ranked_keys, expected)
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def hit_keys(hits: Sequence[SearchHit]) -> list[str]:
    """Return the article keys of hits in rank order."""
    return [h.article_key for h in hits]


def percentile(values: Sequence[float], q: float) -> float:
    """Return the q-th percentile (linear interpolation, as numpy's default)."""
    return float(np.percentile(np.asarray(values, dtype=float), q))


# ---------------------------------------------------------------- aggregation


def score_question(ranked_keys: Sequence[str], expected: Sequence[str], mrr_cutoff: int) -> dict:
    """Return recall@1, recall@5 and reciprocal rank for one ranked list."""
    return {
        "recall@1": recall_at_k(ranked_keys, expected, 1),
        "recall@5": recall_at_k(ranked_keys, expected, 5),
        "rr": reciprocal_rank(ranked_keys, expected, mrr_cutoff),
    }


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean; NaN for an empty input."""
    vals = list(values)
    return sum(vals) / len(vals) if vals else float("nan")


def group_scores(per_question: Sequence[dict], key: str) -> dict[tuple[str, str, str], dict]:
    """Average recall@5 and MRR per (db, mode, group value); `key` is 'type' or 'trick'."""
    buckets: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in per_question:
        group = row[key] if row[key] is not None else "none"
        buckets[(row["db"], row["mode"], group)].append(row)
    return {
        k: {
            "n": len(rows),
            "recall@5": mean(r["recall@5"] for r in rows),
            "mrr": mean(r["rr"] for r in rows),
        }
        for k, rows in buckets.items()
    }


# ---------------------------------------------------------------- report


def _fmt(value: float, digits: int = 3) -> str:
    return "–" if value is None or value != value else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_report(data: dict[str, Any]) -> str:
    """Render results/report.md from the raw results structure (no conclusions)."""
    meta, summary = data["meta"], data["summary"]
    env, cfg = meta["environment"], meta["config"]
    out: list[str] = ["# Retrieval evaluation: Qdrant vs Milvus", ""]

    out += ["## Environment", ""]
    out += [f"- **{k}:** {v}" for k, v in env.items()]
    out += [""]
    out += ["## Setup", ""]
    out += [f"- **{k}:** {v}" for k, v in cfg.items()]
    out += [""]

    out += ["## Fairness checks", ""]
    out += [
        f"- {'PASS' if c['passed'] else 'FAIL'} — {c['check']}: {c['detail']}"
        for c in data["fairness"]
    ]
    out += [""]
    if data.get("fairness_notes"):
        out += ["### Fairness notes", ""]
        out += [f"- {n}" for n in data["fairness_notes"]] + [""]

    probe = data.get("consistency_probe")
    if probe:
        measured = probe["measured_level"]
        out += ["### Fairness note: Milvus consistency level", ""]
        out += [
            "Each question searched once per level and mode after the same warm-up, on the "
            f"same data; top 5 compared with the measured run ({measured}). Latency here is a "
            "separate probe, not part of the main table.",
            "",
        ]
        rows = []
        for r in probe["rows"]:
            n_changed = len(r["top5_changed"])
            same = "yes" if not n_changed else f"no ({', '.join(r['top5_changed'])})"
            rows.append([r["level"], r["mode"], _fmt(r["p50_ms"], 1), str(r["samples"]), same])
        out += [
            _table(
                ["consistency", "mode", "p50 (ms)", "queries", f"top 5 same as {measured} run"],
                rows,
            ),
            "",
        ]

    out += ["## Main comparison", ""]
    header = [
        "DB", "Mode", "Recall@1", "Recall@5", f"MRR@{cfg['mrr_cutoff']}",
        "Search p50 (ms)", "Search p95 (ms)", "Ingest (s)", "RAM idle (MiB)", "RAM peak (MiB)",
    ]  # fmt: skip
    rows = []
    for s in summary:
        ram = data["memory"].get(s["db"], {})
        ingest = data["ingest"].get(s["db"], {})
        rows.append(
            [
                s["db"],
                s["mode"],
                _fmt(s["recall@1"]),
                _fmt(s["recall@5"]),
                _fmt(s["mrr"]),
                _fmt(s["p50_ms"], 1),
                _fmt(s["p95_ms"], 1),
                _fmt(ingest.get("seconds"), 2),
                _fmt(ram.get("idle_mib"), 0),
                _fmt(ram.get("peak_mib"), 0),
            ]
        )
    out += [_table(header, rows), ""]
    out += [
        f"Ingest time and RAM are per DB (same value for both modes). Latency: "
        f"{cfg['latency_samples']}. RAM: {cfg['ram_method']}.",
        "",
    ]

    for key, title in (("type", "type"), ("trick", "trick")):
        groups = data["breakdown"][key]
        names = sorted({g for (_, _, g) in (tuple(k.split("|")) for k in groups)})
        combos = [(s["db"], s["mode"]) for s in summary]
        out += [f"## Quality by {title} (Recall@5 / MRR)", ""]
        header = [title, "n"] + [f"{db} {mode}" for db, mode in combos]
        rows = []
        for name in names:
            first = groups.get(f"{combos[0][0]}|{combos[0][1]}|{name}", {})
            row = [name, str(first.get("n", 0))]
            for db, mode in combos:
                g = groups.get(f"{db}|{mode}|{name}")
                row.append(f"{_fmt(g['recall@5'], 2)} / {_fmt(g['mrr'], 2)}" if g else "–")
            rows.append(row)
        out += [_table(header, rows), ""]

    out += ["## Misses (expected article not in top 5)", ""]
    for s in summary:
        misses = [
            r
            for r in data["per_question"]
            if r["db"] == s["db"] and r["mode"] == s["mode"] and r["recall@5"] == 0
        ]
        out += [f"### {s['db']} · {s['mode']} ({len(misses)} misses)", ""]
        if misses:
            rows = [
                [
                    r["question_id"],
                    r["question"],
                    r["trick"] or "–",
                    ", ".join(r["expected"]),
                    ", ".join(r["ranked_keys"][:5]),
                ]
                for r in misses
            ]
            out += [_table(["id", "question", "trick", "expected", "got top 5"], rows)]
        else:
            out += ["None."]
        out += [""]

    out += ["## Questions where Qdrant and Milvus top 5 differ", ""]
    diffs = data["top5_differences"]
    if diffs is None:
        out += ["Not computed (only one DB evaluated).", ""]
    elif not diffs:
        out += ["None: same top 5 (articles and order) for every question and mode.", ""]
    else:
        rows = [
            [
                d["mode"],
                d["question_id"],
                d["question"],
                ", ".join(d["qdrant"]),
                ", ".join(d["milvus"]),
            ]
            for d in diffs
        ]
        out += [_table(["mode", "id", "question", "qdrant top 5", "milvus top 5"], rows), ""]

    if data.get("consistency_notes"):
        out += ["## Run-to-run consistency", ""]
        out += [f"- {n}" for n in data["consistency_notes"]] + [""]
    return "\n".join(out)
