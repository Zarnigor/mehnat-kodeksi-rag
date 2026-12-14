"""Ingest the labor code into each vector DB and evaluate retrieval.

Usage:
    python -m src.main                  # all available stores
    python -m src.main --stores qdrant  # only some
"""
import argparse
import json
import logging
import time

from src.bm25 import BM25Baseline
from src.config import settings
from src.embedder import embed, embed_queries
from src.evaluate import aggregate, score_question
from src.loader import load_articles, load_questions

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("main")


def build_store(name: str):
    """Import lazily so a missing client library only breaks that one store."""
    if name == "qdrant":
        from src.stores.qdrant_store import QdrantStore
        return QdrantStore()
    raise ValueError(f"unknown store: {name}")


def run_questions(search_fn, questions) -> list[dict]:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        retrieved = search_fn(q)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({
            "q_id": q.q_id, "type": q.type, "trick": q.trick,
            "retrieved": retrieved, "expected": q.expected_ids,
            "ms": ms, **score_question(retrieved, q.expected_ids),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stores", nargs="*", default=["qdrant"])
    args = parser.parse_args()

    articles = load_articles(settings.data_path)
    questions = load_questions(settings.questions_path, {a.id for a in articles})
    log.info("%d articles, %d questions", len(articles), len(questions))

    doc_vecs = embed([a.embed_text() for a in articles])
    q_vecs = embed_queries([q.question for q in questions])
    qvec = {q.q_id: q_vecs[i] for i, q in enumerate(questions)}
    k = settings.top_k

    report: dict[str, dict] = {}
    details: dict[str, list] = {}

    bm25 = BM25Baseline(articles)
    rows = run_questions(lambda q: bm25.search(q.question, k), questions)
    report["bm25"] = {"metrics": aggregate(rows)}
    details["bm25"] = rows

    for name in args.stores:
        try:
            store = build_store(name)
            t0 = time.perf_counter()
            store.create(doc_vecs.shape[1])
            store.upsert(articles, doc_vecs)
            ingest_s = time.perf_counter() - t0
            rows = run_questions(lambda q: store.search(qvec[q.q_id], k), questions)
            store.close()
        except Exception as exc:  # keep going: one broken DB shouldn't kill the run
            log.error("%s failed: %s", name, exc)
            report[name] = {"error": str(exc)}
            continue
        report[name] = {"ingest_s": round(ingest_s, 2), "metrics": aggregate(rows)}
        details[name] = rows

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    (settings.results_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (settings.results_dir / "details.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'store':<10}{'group':<10}{'n':>3}{'recall@'+str(k):>10}{'mrr':>8}{'ms':>8}")
    for name, rep in report.items():
        if "error" in rep:
            print(f"{name:<10}ERROR: {rep['error']}")
            continue
        for grp in ("all", "baseline", "hard"):
            m = rep["metrics"].get(grp)
            if m:
                print(f"{name:<10}{grp:<10}{m['n']:>3}{m['recall']:>10}{m['mrr']:>8}{m['ms_avg']:>8}")
        if "ingest_s" in rep:
            print(f"{name:<10}ingest: {rep['ingest_s']} s")


if __name__ == "__main__":
    main()