"""Ping Qdrant and Milvus and print their status. Exit code 1 if any is down."""

import sys
import time
from collections.abc import Callable

from app.core.config import get_settings


def _timed(name: str, fn: Callable[[], str]) -> bool:
    """Run a check, print one status line, and return True on success."""
    start = time.perf_counter()
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001 - report any connection failure
        print(f"[FAIL] {name:<7} {type(exc).__name__}: {exc}")
        return False
    ms = (time.perf_counter() - start) * 1000
    print(f"[ OK ] {name:<7} {detail} ({ms:.0f} ms)")
    return True


def main() -> int:
    """Check both databases and return a process exit code."""
    s = get_settings()

    def qdrant() -> str:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=s.qdrant_url, timeout=5)
        n = len(client.get_collections().collections)
        return f"{s.qdrant_url} collections={n}"

    def milvus() -> str:
        from pymilvus import MilvusClient

        client = MilvusClient(uri=s.milvus_uri, timeout=5)
        n = len(client.list_collections())
        return f"{s.milvus_uri} collections={n}"

    results = [_timed("qdrant", qdrant), _timed("milvus", milvus)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
