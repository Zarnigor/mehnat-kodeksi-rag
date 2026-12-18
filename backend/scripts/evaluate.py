"""Benchmark retrieval quality and speed of Qdrant and Milvus on the same data and questions.

Steps: validate questions -> embed all questions once -> fresh ingest per DB (timed) -> wait
for HNSW -> fairness checks (abort on failure) -> idle RAM -> warm-up + timed search runs with
peak-RAM sampling -> results/raw.json and results/report.md.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from importlib.metadata import version as pkg_version

# gRPC (pymilvus) logs a line on every fork; docker stats runs in subprocesses.
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

from app.adapters import STORE_NAMES, make_store  # noqa: E402
from app.core.config import REPO_ROOT, Settings, get_settings
from app.domain.models import Embedding
from app.ports.vector_store import VectorStore
from app.services.embedder import make_bge_m3_encoder
from app.services.evaluate import (
    MRR_CUTOFF,
    group_scores,
    hit_keys,
    load_eval_questions,
    mean,
    percentile,
    render_report,
    score_question,
    validate_eval_questions,
)
from app.services.ingest import ingest, load_prepared, wait_until_indexed

MODES = ("dense", "hybrid")
WARMUP = 5
COMPOSE_PROJECT = "mehnat-kodeksi-rag"
# Every container a DB needs, so its RAM footprint is complete.
DB_SERVICES = {"qdrant": ["qdrant"], "milvus": ["milvus", "etcd", "minio"]}
INDEX_TIMEOUT_S = 300
CONSISTENCY_LEVELS = ("Strong", "Bounded", "Session", "Eventually")


# ---------------------------------------------------------------- docker / environment


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def containers_for(db: str) -> list[str]:
    """Return the running container names of a DB's compose services."""
    names = []
    for service in DB_SERVICES[db]:
        out = _run(
            [
                "docker",
                "ps",
                "--filter",
                f"label=com.docker.compose.project={COMPOSE_PROJECT}",
                "--filter",
                f"label=com.docker.compose.service={service}",
                "--format",
                "{{.Names}}",
            ]
        )
        if not out:
            raise RuntimeError(f"container for service {service!r} is not running")
        names += out.splitlines()
    return names


_UNITS = {
    "b": 1 / 2**20,
    "kib": 1 / 1024,
    "mib": 1,
    "gib": 1024,
    "kb": 1e3 / 2**20,
    "mb": 1e6 / 2**20,
    "gb": 1e9 / 2**20,
}


def _to_mib(text: str) -> float:
    num = text.rstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return float(num) * _UNITS[text[len(num) :].lower()]


def memory_mib(containers: list[str]) -> float:
    """Sum the current memory usage (docker stats) of the given containers, in MiB."""
    out = _run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", *containers])
    return sum(_to_mib(line.split("/")[0].strip()) for line in out.splitlines())


class MemorySampler:
    """Samples a DB's total container memory in a background thread (docker stats)."""

    def __init__(self, containers: list[str]) -> None:
        """Bind to a DB's containers."""
        self.containers = containers
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(memory_mib(self.containers))

    def __enter__(self) -> "MemorySampler":
        """Start sampling."""
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop sampling and take one final sample."""
        self._stop.set()
        self._thread.join()
        self.samples.append(memory_mib(self.containers))  # at least one sample at the end


def environment(stores: dict[str, VectorStore]) -> dict[str, str]:
    """Describe host, Docker VM and software versions."""

    def sysctl(name: str) -> str:
        try:
            return _run(["sysctl", "-n", name])
        except (OSError, subprocess.CalledProcessError):
            return ""

    mem = sysctl("hw.memsize")
    docker = _run(
        [
            "docker",
            "info",
            "--format",
            "{{.NCPU}}|{{.MemTotal}}|{{.OperatingSystem}}|{{.ServerVersion}}",
        ]
    )
    ncpu, memtotal, dos, dver = docker.split("|")
    env = {
        "Date (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "Host OS": platform.platform(),
        "CPU": sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine(),
        "Host RAM": f"{int(mem) / 2**30:.0f} GiB" if mem else "unknown",
        "Docker VM": f"{dos}, Docker {dver}, {ncpu} CPUs, {int(memtotal) / 2**30:.1f} GiB RAM",
        "Python": platform.python_version(),
    }
    for name, store in stores.items():
        env[f"{name.capitalize()} server"] = store.server_version()
    env["Clients"] = (
        f"qdrant-client {pkg_version('qdrant-client')}, pymilvus {pkg_version('pymilvus')}"
    )
    return env


# ---------------------------------------------------------------- benchmark steps


def search_fn(store: VectorStore, mode: str, top_k: int):
    """Return a function running exactly the timed search call for one mode."""
    if mode == "dense":
        return lambda e: store.search_dense(e.dense, top_k)
    return lambda e: store.search_hybrid(e.dense, (e.sparse_indices, e.sparse_values), top_k)


def fairness_checks(
    stores: dict[str, VectorStore],
    settings: Settings,
    n_chunks: int,
    top_k: int,
    expected_keys: set[str],
) -> list[dict]:
    """Run the pre-measurement checks; each is {'check', 'passed', 'detail'}."""
    checks = []
    counts = {db: s.count() for db, s in stores.items()}
    checks.append(
        {
            "check": "same chunk count in every collection",
            "passed": all(c == n_chunks for c in counts.values()),
            "detail": ", ".join(f"{db}={c}" for db, c in counts.items())
            + f", source chunks={n_chunks}",
        }
    )
    for db, store in stores.items():
        rep = store.index_report()
        checks.append(
            {
                "check": f"{db}: HNSW built and used (no exact-search fallback)",
                "passed": rep.hnsw_ready,
                "detail": f"index={rep.index_type}; " + "; ".join(rep.notes),
            }
        )
        same = (rep.hnsw_m, rep.hnsw_ef_construct) == (settings.hnsw_m, settings.hnsw_ef_construct)
        checks.append(
            {
                "check": f"{db}: HNSW params read back from the DB match config",
                "passed": same,
                "detail": f"M={rep.hnsw_m}, ef_construct={rep.hnsw_ef_construct} "
                f"(config M={settings.hnsw_m}, ef_construct={settings.hnsw_ef_construct})",
            }
        )
        missing = sorted(expected_keys - store.article_keys())
        checks.append(
            {
                "check": f"{db}: every expected_article_key is ingested",
                "passed": not missing,
                "detail": f"missing: {missing}" if missing else f"all {len(expected_keys)} present",
            }
        )
    checks.append(
        {
            "check": "same search params for every DB",
            "passed": True,
            "detail": f"one Settings object for all: ef_search={settings.hnsw_ef_search}, "
            f"top_k={top_k}, candidate_k={settings.candidate_k}, rrf_k={settings.rrf_k}, "
            f"metric={settings.distance_metric}",
        }
    )
    return checks


# ---------------------------------------------------------------- main


def main() -> int:
    """Run the evaluation and write results/raw.json and results/report.md."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="timed runs per question")
    parser.add_argument("--top-k", type=int, default=settings.eval_top_k, help="results per search")
    parser.add_argument("--db", choices=[*STORE_NAMES, "all"], default="all")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    args = parser.parse_args()
    if args.top_k < 5 or args.runs < 1:
        parser.error("--top-k must be >= 5 (Recall@5) and --runs >= 1")
    dbs = list(STORE_NAMES) if args.db == "all" else [args.db]
    modes = list(MODES) if args.mode == "all" else [args.mode]
    mrr_cutoff = min(MRR_CUTOFF, args.top_k)
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    # 1. Questions must be valid before anything is measured.
    chunks, embeddings = load_prepared(settings)
    questions = load_eval_questions(settings.eval_questions_path)
    problems = validate_eval_questions(questions, {c.article_key for c in chunks})
    if problems:
        print("Invalid eval questions; nothing was measured:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    expected_keys = {k for q in questions for k in q.expected_article_keys}
    print(f"{len(questions)} questions, {len(chunks)} chunks; DBs={dbs} modes={modes}")

    # 2. Embed every question once; the same vectors go to both DBs.
    encode = make_bge_m3_encoder(
        settings.embed_model, settings.embed_batch_size, settings.embed_max_length
    )
    dense, sparse = encode([q.question for q in questions])
    q_emb = [Embedding(d, i, v) for d, (i, v) in zip(dense, sparse, strict=True)]

    stores = {db: make_store(db, settings) for db in dbs}
    containers = {db: containers_for(db) for db in dbs}
    peak_samples: dict[str, list[float]] = {db: [] for db in dbs}

    # 3. Fresh ingest per DB (same method as scripts/ingest.py), then wait for HNSW.
    ingest_info: dict[str, dict] = {}
    for db, store in stores.items():
        store.drop()
        with MemorySampler(containers[db]) as sampler:
            seconds = ingest(store, chunks, embeddings)
            # On timeout the HNSW fairness check fails with the store's own notes.
            _, waited = wait_until_indexed(store, INDEX_TIMEOUT_S)
        peak_samples[db] += sampler.samples
        ingest_info[db] = {"seconds": seconds, "hnsw_wait_seconds": waited}
        print(f"{db}: ingest {seconds:.2f}s, HNSW ready after {waited:.1f}s more")

    # 4. Fairness checks: abort before measuring if any fails.
    checks = fairness_checks(stores, settings, len(chunks), args.top_k, expected_keys)
    fairness_notes = []
    if "milvus" in stores:
        level = settings.milvus_consistency_level
        why = (
            " Why: the data is static during measurement (ingest is flushed and every row is in "
            "a sealed, HNSW-indexed segment before the first search), Bounded is Milvus' "
            "default, and Strong adds a timestamp-sync wait to every search call. Qdrant has no "
            "per-query consistency wait (writes were acknowledged with wait=True)."
            if level == "Bounded"
            else ""
        )
        fairness_notes.append(
            f"Milvus was measured with consistency_level={level} (MILVUS_CONSISTENCY_LEVEL).{why}"
        )
    if "qdrant" in stores:
        fairness_notes.append(
            "Segment layout differs by engine design: Qdrant splits the collection into "
            "several segments, each with its own HNSW graph; Milvus serves sealed segments "
            "(see the HNSW check details for counts)."
        )
    for c in checks:
        print(f"{'PASS' if c['passed'] else 'FAIL'} {c['check']}: {c['detail']}")
    meta = {
        "environment": environment(stores),
        "config": {
            "embedding": f"{settings.embed_model} (dense {settings.dense_dim}-d + sparse), "
            "questions embedded once and reused",
            "metric": settings.distance_metric,
            "HNSW": f"M={settings.hnsw_m}, ef_construct={settings.hnsw_ef_construct}, "
            f"ef_search={settings.hnsw_ef_search}",
            "top_k per search": args.top_k,
            "candidates per leg (candidate_k)": settings.candidate_k,
            "hybrid fusion": f"RRF k={settings.rrf_k} in application code, article-level",
            "mrr_cutoff": mrr_cutoff,
            "questions": len(questions),
            "chunks": len(chunks),
            "runs per question": args.runs,
            "warm-up queries per DB × mode": WARMUP,
            "run order": " → ".join(f"{db}/{m}" for db in dbs for m in modes),
            "latency_samples": f"{args.runs} runs × {len(questions)} questions per DB × mode, "
            "timing only the store search call (incl. fusion for hybrid)",
            "ram_method": "docker stats, sum of the DB's containers "
            f"({'; '.join(f'{db}: ' + '+'.join(DB_SERVICES[db]) for db in dbs)}); "
            "idle = median of 3 samples after ingest+indexing settled; "
            "peak = max sample during ingest and search "
            "(~1-2 s sampling interval, short spikes can be missed)",
        },
    }
    if not all(c["passed"] for c in checks):
        (out_dir / "raw.json").write_text(
            json.dumps(
                {
                    "meta": meta,
                    "fairness": checks,
                    "fairness_notes": fairness_notes,
                    "aborted": True,
                },
                ensure_ascii=False,
                indent=1,
            )
        )
        print("Fairness check failed; nothing was measured. See results/raw.json.")
        return 1

    # 5. Idle RAM, after everything has settled.
    time.sleep(10)
    memory: dict[str, dict] = {}
    for db in dbs:
        idle = [memory_mib(containers[db]) for _ in range(3)]
        memory[db] = {"idle_mib": statistics.median(idle), "containers": containers[db]}

    # 6. Warm-up, then timed runs.
    runs: list[dict] = []
    for db, store in stores.items():
        with MemorySampler(containers[db]) as sampler:
            for mode in modes:
                search = search_fn(store, mode, args.top_k)
                for emb in q_emb[:WARMUP]:
                    search(emb)
                for run in range(1, args.runs + 1):
                    for q, emb in zip(questions, q_emb, strict=True):
                        start = time.perf_counter()
                        hits = search(emb)
                        ms = (time.perf_counter() - start) * 1000
                        runs.append(
                            {
                                "db": db,
                                "mode": mode,
                                "run": run,
                                "question_id": q.id,
                                "latency_ms": ms,
                                "ranked_keys": hit_keys(hits),
                            }
                        )
                print(f"{db}/{mode}: done")
        peak_samples[db] += sampler.samples
        memory[db]["peak_mib"] = max(peak_samples[db])
        memory[db]["samples"] = len(peak_samples[db])

    # 6b. Milvus consistency probe: every question once per level and mode (after warm-up),
    # compared with the measured run 1. Not part of the main table.
    probe = None
    if "milvus" in stores:
        measured = {
            (r["mode"], r["question_id"]): r["ranked_keys"][:5]
            for r in runs
            if r["db"] == "milvus" and r["run"] == 1
        }
        probe = {"measured_level": settings.milvus_consistency_level, "rows": []}
        for level in CONSISTENCY_LEVELS:
            store = make_store(
                "milvus", settings.model_copy(update={"milvus_consistency_level": level})
            )
            for mode in modes:
                search = search_fn(store, mode, args.top_k)
                for emb in q_emb[:WARMUP]:
                    search(emb)
                lat, changed = [], []
                for q, emb in zip(questions, q_emb, strict=True):
                    start = time.perf_counter()
                    hits = search(emb)
                    lat.append((time.perf_counter() - start) * 1000)
                    if hit_keys(hits)[:5] != measured[(mode, q.id)]:
                        changed.append(q.id)
                probe["rows"].append(
                    {
                        "level": level,
                        "mode": mode,
                        "p50_ms": percentile(lat, 50),
                        "samples": len(lat),
                        "top5_changed": changed,
                    }
                )
            print(f"probe milvus consistency={level}: done")

    # 7. Metrics (quality from run 1; later runs are checked for identical rankings).
    by_id = {q.id: q for q in questions}
    per_question, summary, notes = [], [], []
    for db in dbs:
        for mode in modes:
            mine = [r for r in runs if r["db"] == db and r["mode"] == mode]
            for q in questions:
                q_runs = [r for r in mine if r["question_id"] == q.id]
                if any(r["ranked_keys"] != q_runs[0]["ranked_keys"] for r in q_runs):
                    notes.append(f"{db}/{mode} {q.id}: ranking differs between runs")
                keys = q_runs[0]["ranked_keys"]
                per_question.append(
                    {
                        "db": db,
                        "mode": mode,
                        "question_id": q.id,
                        "question": q.question,
                        "type": q.type,
                        "trick": q.trick,
                        "expected": q.expected_article_keys,
                        "ranked_keys": keys,
                        **score_question(keys, q.expected_article_keys, mrr_cutoff),
                    }
                )
            scored = [p for p in per_question if p["db"] == db and p["mode"] == mode]
            lat = [r["latency_ms"] for r in mine]
            summary.append(
                {
                    "db": db,
                    "mode": mode,
                    "recall@1": mean(p["recall@1"] for p in scored),
                    "recall@5": mean(p["recall@5"] for p in scored),
                    "mrr": mean(p["rr"] for p in scored),
                    "p50_ms": percentile(lat, 50),
                    "p95_ms": percentile(lat, 95),
                    "latency_samples": len(lat),
                }
            )

    diffs = None
    if len(dbs) == 2:
        diffs = []
        for mode in modes:
            for q in questions:
                tops = {
                    p["db"]: p["ranked_keys"][:5]
                    for p in per_question
                    if p["mode"] == mode and p["question_id"] == q.id
                }
                if tops["qdrant"] != tops["milvus"]:
                    diffs.append(
                        {
                            "mode": mode,
                            "question_id": q.id,
                            "question": by_id[q.id].question,
                            "qdrant": tops["qdrant"],
                            "milvus": tops["milvus"],
                        }
                    )

    breakdown = {
        key: {"|".join(k): v for k, v in group_scores(per_question, key).items()}
        for key in ("type", "trick")
    }
    data = {
        "meta": meta,
        "fairness": checks,
        "fairness_notes": fairness_notes,
        "consistency_probe": probe,
        "ingest": ingest_info,
        "memory": memory,
        "summary": summary,
        "breakdown": breakdown,
        "per_question": per_question,
        "top5_differences": diffs,
        "consistency_notes": notes,
        "runs": runs,
    }
    (out_dir / "raw.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    (out_dir / "report.md").write_text(render_report(data), encoding="utf-8")
    print(f"Wrote {out_dir / 'raw.json'} and {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
