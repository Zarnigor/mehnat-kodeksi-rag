"""FastAPI application: search, ask, compare and health endpoints."""

import logging
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.domain.models import AskError, AskResult, SearchFilters, SearchHit
from app.ports.llm import LLMClient, LLMError
from app.ports.vector_store import VectorStore
from app.services.rag import LLMNotConfiguredError, RagService
from app.services.retriever import (
    AllVectorStoresUnavailableError,
    DbName,
    Mode,
    Retriever,
    VectorStoreUnavailableError,
)

log = logging.getLogger("api")
DBS: tuple[DbName, ...] = ("qdrant", "milvus")


@dataclass
class Services:
    """Everything the endpoints need; tests inject fakes here."""

    settings: Settings
    retriever: Retriever
    rag: RagService
    llm: LLMClient | None


def build_services(settings: Settings) -> Services:
    """Create real services: load the embedder once, build stores lazily, LLM if keyed."""
    from app.adapters import make_store
    from app.adapters.anthropic_llm import AnthropicLLM
    from app.services.embedder import QueryEmbedder, make_bge_m3_encoder

    embedder = QueryEmbedder(
        make_bge_m3_encoder(settings.embed_model, 1, settings.embed_max_length)
    )
    embedder.embed("warmup")  # load the model now, not on the first request
    cache: dict[str, VectorStore] = {}

    def get_store(name: str) -> VectorStore:
        # Built on first use and cached only on success, so a DB that was down at startup
        # (or went down later) recovers without restarting the API.
        if name not in cache:
            cache[name] = make_store(name, settings)
        return cache[name]

    retriever = Retriever(get_store, embedder)
    llm = AnthropicLLM(settings) if settings.anthropic_api_key else None
    return Services(settings, retriever, RagService(retriever, llm, settings), llm)


class SearchRequest(BaseModel):
    """Body of POST /search."""

    query: str = Field(min_length=1, max_length=2000)
    db: DbName
    mode: Mode = "hybrid"
    top_k: int | None = Field(default=None, ge=1)
    filters: SearchFilters | None = None


class SearchResponse(BaseModel):
    """Response of POST /search."""

    hits: list[SearchHit]
    latency_ms: dict[str, float]


class AskRequest(BaseModel):
    """Body of POST /ask."""

    question: str = Field(min_length=1, max_length=2000)
    db: DbName
    mode: Mode = "hybrid"
    top_k: int | None = Field(default=None, ge=1)


class CompareRequest(BaseModel):
    """Body of POST /ask/compare."""

    question: str = Field(min_length=1, max_length=2000)
    mode: Mode = "hybrid"
    top_k: int | None = Field(default=None, ge=1)


class CompareResponse(BaseModel):
    """Response of POST /ask/compare; a failed DB's entry is {"error": ...}."""

    qdrant: AskResult | AskError
    milvus: AskResult | AskError


def _error(status: int, code: str, message: str, **extra: object) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "message": message, **extra})


def create_app(services: Services | None = None) -> FastAPI:
    """Build the FastAPI app. Pass `services` to inject fakes (tests); otherwise real ones."""
    settings = services.settings if services else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_services(settings)
        yield

    app = FastAPI(title="Mehnat kodeksi RAG", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(VectorStoreUnavailableError)
    async def _store_down(_: Request, exc: VectorStoreUnavailableError) -> JSONResponse:
        log.warning("vector store failure: %s", exc)
        return _error(503, "vector_store_unavailable", exc.message, db=exc.db)

    @app.exception_handler(AllVectorStoresUnavailableError)
    async def _all_stores_down(_: Request, exc: AllVectorStoresUnavailableError) -> JSONResponse:
        log.warning("all vector stores failed: %s", exc)
        return _error(503, "all_vector_stores_unavailable", str(exc), databases=exc.failures)

    @app.exception_handler(LLMNotConfiguredError)
    async def _llm_missing(_: Request, exc: LLMNotConfiguredError) -> JSONResponse:
        return _error(503, "llm_not_configured", str(exc))

    @app.exception_handler(LLMError)
    async def _llm_failed(_: Request, exc: LLMError) -> JSONResponse:
        log.warning("llm failure: %s", exc)
        return _error(502, "llm_error", str(exc))

    def svc(request: Request) -> Services:
        return request.app.state.services

    def resolve_top_k(s: Services, top_k: int | None) -> int:
        return min(top_k or s.settings.top_k, s.settings.max_top_k)

    @app.get("/health")
    def health(request: Request) -> dict:
        s = svc(request)
        dbs = {db: s.retriever.health(db) for db in DBS}
        llm = {
            "provider": s.settings.llm_provider,
            "model": s.settings.llm_model,
            "configured": s.llm is not None,
        }
        ok = all(d["status"] == "ok" for d in dbs.values()) and llm["configured"]
        return {"status": "ok" if ok else "degraded", "databases": dbs, "llm": llm}

    @app.post("/search")
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        s = svc(request)
        emb, embed_ms = s.retriever.embed(body.query)
        res = s.retriever.search(
            body.db, body.mode, emb, resolve_top_k(s, body.top_k), body.filters
        )
        return SearchResponse(
            hits=res.hits, latency_ms={"embed": embed_ms, "search": res.search_ms}
        )

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResult:
        s = svc(request)
        return s.rag.ask(body.question, body.db, body.mode, resolve_top_k(s, body.top_k))

    @app.post("/ask/compare")
    def compare(body: CompareRequest, request: Request) -> CompareResponse:
        s = svc(request)
        top_k = resolve_top_k(s, body.top_k)
        shared = s.retriever.embed(body.question)  # embed once for both DBs
        tasks: dict[str, Callable[[], AskResult]] = {
            db: (lambda db=db: s.rag.ask(body.question, db, body.mode, top_k, shared)) for db in DBS
        }
        with ThreadPoolExecutor(max_workers=len(DBS)) as pool:
            futures = {db: pool.submit(fn) for db, fn in tasks.items()}
        # Both branches have finished here, so one failure never hides the other's outcome.
        entries: dict[str, AskResult | AskError] = {}
        failed: dict[str, VectorStoreUnavailableError | LLMError] = {}
        for db, future in futures.items():
            exc = future.exception()
            if exc is None:
                entries[db] = future.result()
            elif isinstance(exc, VectorStoreUnavailableError | LLMError):
                log.warning("compare: %s failed: %s", db, exc)
                failed[db] = exc
                message = exc.message if isinstance(exc, VectorStoreUnavailableError) else str(exc)
                entries[db] = AskError(error=message)
            else:
                raise exc  # unexpected: a bug, not a provider failure
        if len(failed) == len(DBS):
            llm_failures = [e for e in failed.values() if isinstance(e, LLMError)]
            if llm_failures:
                raise llm_failures[0]  # the LLM is failing: 502, not a DB outage
            raise AllVectorStoresUnavailableError(
                {db: str(getattr(e, "message", e)) for db, e in failed.items()}
            )
        return CompareResponse(**entries)

    return app


app = create_app()
