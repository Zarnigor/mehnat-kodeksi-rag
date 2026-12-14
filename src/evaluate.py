"""Retrieval metrics: Recall@k, Hit@k, MRR, aggregated per question type."""
from collections import defaultdict
from statistics import mean


def score_question(retrieved: list[str], expected: list[str]) -> dict:
    exp = set(expected)
    found = [i for i in retrieved if i in exp]
    rank = next((r for r, i in enumerate(retrieved, 1) if i in exp), None)
    return {
        "recall": len(set(found)) / len(exp),
        "hit": 1.0 if found else 0.0,
        "mrr": 1.0 / rank if rank else 0.0,
    }


def aggregate(rows: list[dict]) -> dict:
    """rows: [{'type':..., 'trick':..., 'recall':..., 'hit':..., 'mrr':..., 'ms':...}]
    Returns metrics for 'all', each type, and each trick."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["type"]].append(r)
        if r.get("trick"):
            groups[f"trick:{r['trick']}"].append(r)
    return {
        g: {
            "n": len(rs),
            "recall": round(mean(r["recall"] for r in rs), 3),
            "hit": round(mean(r["hit"] for r in rs), 3),
            "mrr": round(mean(r["mrr"] for r in rs), 3),
            "ms_avg": round(mean(r["ms"] for r in rs), 1),
        }
        for g, rs in groups.items()
    }