"""Integration tests against the running Qdrant and Milvus containers.

Run with: docker compose up -d && uv run python -m scripts.prepare && uv run pytest -m integration
"""

import pytest

from app.adapters import STORE_NAMES, make_store
from app.core.config import get_settings
from app.domain.models import SearchFilters
from app.services.embedder import make_bge_m3_encoder
from app.services.ingest import (
    EmbeddingsNotReadyError,
    ingest,
    load_prepared,
    wait_until_indexed,
)

pytestmark = pytest.mark.integration

QUERY = "Ishga olayotganda dastlabki sinov muddati qancha bo'lishi mumkin?"
EXPECTED_ARTICLE = 130  # "Dastlabki sinov muddati"


@pytest.fixture(scope="module")
def settings():
    return get_settings()


@pytest.fixture(scope="module")
def prepared(settings):
    try:
        return load_prepared(settings)
    except (EmbeddingsNotReadyError, FileNotFoundError) as exc:
        pytest.skip(f"embeddings not prepared: {exc}")


@pytest.fixture(scope="module")
def query_vectors(settings):
    encode = make_bge_m3_encoder(settings.embed_model, 1, settings.embed_max_length)
    dense, sparse = encode([QUERY])
    return dense[0], sparse[0]


@pytest.fixture(scope="module", params=STORE_NAMES)
def store(request, settings, prepared):
    try:
        s = make_store(request.param, settings, collection=f"test_{settings.collection_name}")
        s.drop()
    except Exception as exc:  # noqa: BLE001 - any connection error means DB not running
        pytest.skip(f"{request.param} not reachable: {exc}")
    chunks, embeddings = prepared
    ingest(s, chunks, embeddings)
    assert wait_until_indexed(s)[0], s.index_report().notes
    yield s
    s.drop()


def test_count_equals_chunk_count(store, prepared) -> None:
    assert store.count() == len(prepared[0])


def test_reingest_does_not_duplicate(store, prepared) -> None:
    chunks, embeddings = prepared
    ingest(store, chunks, embeddings)
    assert store.count() == len(chunks)
    assert wait_until_indexed(store)[0], store.index_report().notes


def test_dense_search_finds_expected_article(store, settings, prepared, query_vectors) -> None:
    hits = store.search_dense(query_vectors[0], settings.top_k)
    assert len(hits) == settings.top_k
    assert len({h.article_no for h in hits}) == len(hits)
    assert EXPECTED_ARTICLE in [h.article_no for h in hits]
    by_id = {c.id: c.text for c in prepared[0]}
    assert all(h.text == by_id[h.chunk_id] for h in hits)


def test_hybrid_search_finds_expected_article(store, settings, query_vectors) -> None:
    hits = store.search_hybrid(query_vectors[0], query_vectors[1], settings.top_k)
    assert len(hits) == settings.top_k
    assert EXPECTED_ARTICLE in [h.article_no for h in hits]


def test_article_no_filter_is_applied_in_both_dbs(store, settings, query_vectors) -> None:
    filters = SearchFilters(article_no=8)
    dense = store.search_dense(query_vectors[0], 5, filters)
    hybrid = store.search_hybrid(query_vectors[0], query_vectors[1], 5, filters)
    for hits in (dense, hybrid):
        assert {h.article_key for h in hits} == {"8", "8-1"}
