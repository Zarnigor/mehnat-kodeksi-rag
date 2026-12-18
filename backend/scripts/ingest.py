"""Upsert cached chunks + embeddings into Qdrant, Milvus, or both, and log timings."""

import argparse
import logging
import sys

from app.adapters import STORE_NAMES, make_store
from app.core.config import get_settings
from app.services.ingest import (
    EmbeddingsNotReadyError,
    ingest,
    load_prepared,
    wait_until_indexed,
)

log = logging.getLogger("ingest")


def main() -> int:
    """Parse arguments, ingest into the chosen DBs, return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", choices=[*STORE_NAMES, "all"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    try:
        chunks, embeddings = load_prepared(settings)
    except EmbeddingsNotReadyError as exc:
        log.error("%s", exc)
        return 1
    log.info("loaded %d chunks with cached embeddings", len(chunks))

    for name in STORE_NAMES if args.db == "all" else (args.db,):
        store = make_store(name, settings)
        seconds = ingest(store, chunks, embeddings)
        ready, waited = wait_until_indexed(store)
        if not ready:
            log.error(
                "%s: index not ready after %.0fs: %s", name, waited, store.index_report().notes
            )
            return 1
        log.info("%-6s index ready after %.1fs more", name, waited)
        count = store.count()
        log.info("%-6s ingest=%.2fs count=%d expected=%d", name, seconds, count, len(chunks))
        if count != len(chunks):
            log.error("%s count mismatch", name)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
