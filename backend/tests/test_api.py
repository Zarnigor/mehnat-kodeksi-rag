import pytest
from fastapi.testclient import TestClient

from app.api.main import Services, create_app
from app.core.config import Settings
from app.services.embedder import QueryEmbedder
from app.services.rag import NOT_FOUND, RagService
from app.services.retriever import Retriever
from tests.fakes import CountingEncoder, FakeLLM, FakeStore, make_hit

ORIGIN = "http://localhost:3000"


class Env:
    """A fully faked app plus handles to inspect it."""

    def __init__(self, llm: FakeLLM | None, qdrant_down=False, milvus_down=False, hits=None):
        hits = hits if hits is not None else [make_hit("130", 0.9), make_hit("129", 0.8)]
        self.settings = Settings(_env_file=None, frontend_origin=ORIGIN, max_top_k=10, top_k=5)
        self.stores = {
            "qdrant": FakeStore("qdrant", list(hits), down=qdrant_down),
            "milvus": FakeStore("milvus", list(hits), down=milvus_down),
        }
        self.encoder = CountingEncoder()
        retriever = Retriever(lambda n: self.stores[n], QueryEmbedder(self.encoder))
        self.llm = llm
        rag = RagService(retriever, llm, self.settings)
        self.app = create_app(Services(self.settings, retriever, rag, llm))


@pytest.fixture
def make_client():
    clients: list[TestClient] = []

    def factory(**kwargs) -> tuple[TestClient, Env]:
        env = Env(**kwargs)
        client = TestClient(env.app)
        client.__enter__()  # runs lifespan
        clients.append(client)
        return client, env

    yield factory
    for c in clients:
        c.__exit__(None, None, None)


# ---- /health -------------------------------------------------------------------------


def test_health_ok(make_client) -> None:
    client, _ = make_client(llm=FakeLLM())
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["databases"]["qdrant"] == {"status": "ok", "count": 2}
    assert body["llm"] == {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "api_key_env": "GEMINI_API_KEY",
        "configured": True,
    }


def test_health_degraded_when_db_down_and_llm_missing(make_client) -> None:
    client, _ = make_client(llm=None, milvus_down=True)
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["databases"]["milvus"]["status"] == "down"
    assert "milvus is down" in body["databases"]["milvus"]["error"]
    assert body["databases"]["qdrant"]["status"] == "ok"
    assert body["llm"]["configured"] is False


# ---- /search -------------------------------------------------------------------------


def test_search_returns_hits_and_latency(make_client) -> None:
    client, env = make_client(llm=FakeLLM())
    r = client.post("/search", json={"query": "sinov", "db": "qdrant", "mode": "dense"})
    assert r.status_code == 200
    body = r.json()
    assert [h["article_key"] for h in body["hits"]] == ["130", "129"]
    assert set(body["latency_ms"]) == {"embed", "search"}
    assert env.stores["qdrant"].calls == [("dense", 5, None)]
    assert env.stores["milvus"].calls == []


def test_search_passes_filters_and_caps_top_k(make_client) -> None:
    client, env = make_client(llm=FakeLLM())
    r = client.post(
        "/search",
        json={"query": "q", "db": "milvus", "mode": "hybrid", "top_k": 500,
              "filters": {"article_no": 8}},
    )  # fmt: skip
    assert r.status_code == 200
    mode, top_k, filters = env.stores["milvus"].calls[0]
    assert (mode, top_k, filters.article_no) == ("hybrid", 10, 8)


@pytest.mark.parametrize(
    "body",
    [
        {"query": "q", "db": "weaviate"},
        {"query": "q", "db": "qdrant", "mode": "sparse"},
        {"query": "", "db": "qdrant"},
        {"query": "q", "db": "qdrant", "top_k": 0},
        {"query": "q", "db": "qdrant", "filters": {"chapter": "x"}},
    ],
)
def test_search_validation_errors(make_client, body) -> None:
    client, _ = make_client(llm=FakeLLM())
    assert client.post("/search", json=body).status_code == 422


def test_search_db_down_returns_503_naming_the_db(make_client) -> None:
    client, _ = make_client(llm=FakeLLM(), qdrant_down=True)
    r = client.post("/search", json={"query": "q", "db": "qdrant"})
    assert r.status_code == 503
    body = r.json()
    assert body["error"] == "vector_store_unavailable"
    assert body["db"] == "qdrant"
    assert "qdrant is down" in body["message"]
    assert client.post("/search", json={"query": "q", "db": "milvus"}).status_code == 200


# ---- /ask ----------------------------------------------------------------------------


def test_ask_returns_answer_sources_and_latency(make_client) -> None:
    llm = FakeLLM("Sinov muddati 3 oygacha (130-modda).")
    client, _ = make_client(llm=llm)
    r = client.post("/ask", json={"question": "Sinov muddati?", "db": "qdrant", "mode": "hybrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Sinov muddati 3 oygacha (130-modda)."
    assert [s["article_key"] for s in body["sources"]] == ["130", "129"]
    assert set(body["sources"][0]) == {
        "article_no", "article_key", "title", "url", "score", "cited"
    }  # fmt: skip
    lat = body["latency_ms"]
    assert set(lat) == {"embed", "retrieval", "llm", "total"}
    assert lat["total"] == pytest.approx(lat["embed"] + lat["retrieval"] + lat["llm"])


def test_ask_drops_citation_of_article_not_retrieved(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Birinchi (130-modda). Ikkinchi (999-modda)."))
    body = client.post("/ask", json={"question": "q", "db": "milvus"}).json()
    assert body["answer"] == "Birinchi (130-modda). Ikkinchi."


def test_ask_prompt_contains_only_retrieved_articles(make_client) -> None:
    llm = FakeLLM("(130-modda)")
    client, _ = make_client(llm=llm)
    client.post("/ask", json={"question": "Savol matni", "db": "qdrant", "top_k": 1})
    system, user = llm.prompts[0]
    assert "[130-modda]" in user and "[129-modda]" not in user
    assert "Savol matni" in user
    assert "Ma'lumot topilmadi" in system


def test_ask_not_found_is_exact_and_has_no_sources(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("  ma'lumot topilmadi.  "))
    body = client.post("/ask", json={"question": "q", "db": "qdrant"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["sources"] == []


def test_ask_with_no_hits_skips_the_llm(make_client) -> None:
    llm = FakeLLM("should not be used")
    client, _ = make_client(llm=llm, hits=[])
    body = client.post("/ask", json={"question": "q", "db": "qdrant"}).json()
    assert body["answer"] == NOT_FOUND
    assert llm.prompts == []
    assert body["latency_ms"]["llm"] == 0


def test_ask_llm_failure_returns_502(make_client) -> None:
    client, _ = make_client(llm=FakeLLM(error="RateLimitError: slow down"))
    r = client.post("/ask", json={"question": "q", "db": "qdrant"})
    assert r.status_code == 502
    assert r.json()["error"] == "llm_error"
    assert "slow down" in r.json()["message"]


def test_ask_without_llm_key_returns_503(make_client) -> None:
    client, env = make_client(llm=None)
    r = client.post("/ask", json={"question": "q", "db": "qdrant"})
    assert r.status_code == 503
    assert r.json()["error"] == "llm_not_configured"
    assert env.encoder.texts == []  # failed fast, before any embedding work


def test_ask_db_down_returns_503(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("x"), milvus_down=True)
    r = client.post("/ask", json={"question": "q", "db": "milvus"})
    assert r.status_code == 503
    assert r.json()["db"] == "milvus"


# ---- /ask/compare --------------------------------------------------------------------


def test_compare_returns_both_and_embeds_once(make_client) -> None:
    client, env = make_client(llm=FakeLLM("Javob (130-modda)."))
    r = client.post("/ask/compare", json={"question": "Savol", "mode": "dense"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"qdrant", "milvus"}
    assert body["qdrant"]["answer"] == body["milvus"]["answer"] == "Javob (130-modda)."
    assert env.encoder.texts == ["Savol"]
    assert body["qdrant"]["latency_ms"]["embed"] == body["milvus"]["latency_ms"]["embed"]
    assert env.stores["qdrant"].calls and env.stores["milvus"].calls


def test_compare_runs_both_dbs_in_parallel(make_client) -> None:
    # Both LLM calls wait on a 2-party barrier: it only releases if they overlap in time.
    client, _ = make_client(llm=FakeLLM("ok (130-modda)", barrier=2))
    assert client.post("/ask/compare", json={"question": "q"}).status_code == 200


def test_compare_one_db_down_returns_200_with_error_entry(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Javob (130-modda)."), qdrant_down=True)
    r = client.post("/ask/compare", json={"question": "q"})
    assert r.status_code == 200
    body = r.json()
    assert body["qdrant"] == {"error": "ConnectionError: qdrant is down"}
    assert body["milvus"]["answer"] == "Javob (130-modda)."
    assert [s["article_key"] for s in body["milvus"]["sources"]] == ["130", "129"]


def test_compare_other_db_down_mirrors(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Javob (130-modda)."), milvus_down=True)
    body = client.post("/ask/compare", json={"question": "q"}).json()
    assert body["milvus"] == {"error": "ConnectionError: milvus is down"}
    assert body["qdrant"]["answer"] == "Javob (130-modda)."


def test_compare_both_dbs_down_returns_503(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("x"), qdrant_down=True, milvus_down=True)
    r = client.post("/ask/compare", json={"question": "q"})
    assert r.status_code == 503
    body = r.json()
    assert body["error"] == "all_vector_stores_unavailable"
    assert set(body["databases"]) == {"qdrant", "milvus"}
    assert "qdrant is down" in body["databases"]["qdrant"]
    assert "milvus is down" in body["message"]


def test_compare_llm_failing_for_both_is_502_not_a_db_outage(make_client) -> None:
    client, _ = make_client(llm=FakeLLM(error="overloaded"))
    r = client.post("/ask/compare", json={"question": "q"})
    assert r.status_code == 502
    assert r.json()["error"] == "llm_error"


def test_compare_without_llm_key_is_503(make_client) -> None:
    client, _ = make_client(llm=None)
    r = client.post("/ask/compare", json={"question": "q"})
    assert r.status_code == 503
    assert r.json()["error"] == "llm_not_configured"


# ---- strict citations and `cited` flag -----------------------------------------------


def test_sources_carry_cited_flag(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Gap (130-modda)."))
    body = client.post("/ask", json={"question": "q", "db": "qdrant"}).json()
    assert {s["article_key"]: s["cited"] for s in body["sources"]} == {"130": True, "129": False}


def test_answer_without_any_citation_becomes_not_found(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Sinov muddati uch oy."))
    body = client.post("/ask", json={"question": "q", "db": "qdrant"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["sources"] == []


def test_answer_with_only_invalid_citations_becomes_not_found(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("Sinov muddati uch oy (999-modda)."))
    body = client.post("/ask", json={"question": "q", "db": "milvus"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["sources"] == []


def test_answer_with_one_valid_and_one_invalid_citation_is_kept(make_client) -> None:
    client, _ = make_client(llm=FakeLLM("A (130-modda). B (999-modda)."))
    body = client.post("/ask", json={"question": "q", "db": "qdrant"}).json()
    assert body["answer"] == "A (130-modda). B."
    assert [s["cited"] for s in body["sources"]] == [True, False]


# ---- CORS ----------------------------------------------------------------------------


def test_cors_allows_only_the_frontend_origin(make_client) -> None:
    client, _ = make_client(llm=FakeLLM())
    ok = client.get("/health", headers={"Origin": ORIGIN})
    assert ok.headers["access-control-allow-origin"] == ORIGIN
    other = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    pre = client.options(
        "/ask",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"},
    )  # fmt: skip
    assert pre.status_code == 200
