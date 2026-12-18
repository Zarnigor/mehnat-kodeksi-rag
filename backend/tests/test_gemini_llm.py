from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors, types

from app.adapters import make_llm
from app.adapters.anthropic_llm import AnthropicLLM
from app.adapters.gemini_llm import GeminiLLM
from app.api.main import Services, create_app
from app.core.config import Settings
from app.ports.llm import LLMError
from app.services.embedder import QueryEmbedder
from app.services.rag import NOT_FOUND, SYSTEM_PROMPT, RagService
from app.services.retriever import Retriever
from tests.fakes import CountingEncoder, FakeStore, make_hit


def response(text="Javob (130-modda).", finish=types.FinishReason.STOP, block=None):
    """A real GenerateContentResponse, as the SDK would return it."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)]),
                finish_reason=finish,
            )
        ]
        if finish is not None
        else [],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block)
        if block
        else None,
    )


class FakeGenAI:
    """Stands in for genai.Client: records generate_content calls, returns or raises."""

    def __init__(self, result=None, error=None):
        self.calls = []
        self.result, self.error = result, error
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def settings(**overrides) -> Settings:
    base = {"llm_provider": "gemini", "llm_model": "gemini-2.5-flash", "gemini_api_key": "k"}
    return Settings(_env_file=None, **(base | overrides))


def test_request_uses_model_system_instruction_and_limit() -> None:
    fake = FakeGenAI(response())
    llm = GeminiLLM(settings(llm_max_tokens=1234), client=fake)
    assert llm.complete("SYS", "USER") == "Javob (130-modda)."
    [call] = fake.calls
    assert call["model"] == "gemini-2.5-flash"
    assert call["contents"] == "USER"
    assert call["config"].system_instruction == "SYS"
    assert call["config"].max_output_tokens == 1234


def test_thought_parts_are_not_returned() -> None:
    resp = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="thinking...", thought=True), types.Part(text="Javob")],
                ),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )
    assert GeminiLLM(settings(), client=FakeGenAI(resp)).complete("s", "u") == "Javob"


@pytest.mark.parametrize(
    ("resp", "match"),
    [
        (response(finish=types.FinishReason.SAFETY), "declined"),
        (response(finish=types.FinishReason.MAX_TOKENS), "cut off"),
        (response(block=types.BlockedReason.SAFETY), "blocked the prompt"),
        (response(finish=None), "no candidates"),
    ],
)
def test_unusable_responses_raise(resp, match) -> None:
    with pytest.raises(LLMError, match=match):
        GeminiLLM(settings(), client=FakeGenAI(resp)).complete("s", "u")


def test_api_and_network_errors_become_llm_errors() -> None:
    api_err = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "x"}})
    with pytest.raises(LLMError, match="Gemini 429: quota"):
        GeminiLLM(settings(), client=FakeGenAI(error=api_err)).complete("s", "u")
    net_err = httpx.ConnectError("refused")
    with pytest.raises(LLMError, match="connection error"):
        GeminiLLM(settings(), client=FakeGenAI(error=net_err)).complete("s", "u")


def test_factory_picks_provider_and_needs_its_own_key() -> None:
    assert isinstance(make_llm(settings()), GeminiLLM)
    assert make_llm(settings(gemini_api_key="")) is None
    # Anthropic key alone does not configure Gemini, and vice versa.
    assert make_llm(settings(gemini_api_key="", anthropic_api_key="a")) is None
    anthropic = settings(llm_provider="anthropic", llm_model="claude-sonnet-5-5",
                         gemini_api_key="", anthropic_api_key="a")  # fmt: skip
    assert isinstance(make_llm(anthropic), AnthropicLLM)
    assert anthropic.llm_key_name == "ANTHROPIC_API_KEY"


# ---- same RAG rules through the API with Gemini ------------------------------------------


def client_with(fake: FakeGenAI | None, **overrides) -> TestClient:
    s = settings(**overrides)
    stores = {n: FakeStore(n, [make_hit("130"), make_hit("129")]) for n in ("qdrant", "milvus")}
    retriever = Retriever(lambda n: stores[n], QueryEmbedder(CountingEncoder()))
    llm = GeminiLLM(s, client=fake) if fake else None
    return TestClient(create_app(Services(s, retriever, RagService(retriever, llm, s), llm)))


def test_gemini_gets_the_same_system_prompt_and_citations_are_validated() -> None:
    fake = FakeGenAI(response("Sinov 3 oy (130-modda). Yana (999-modda)."))
    with client_with(fake) as c:
        body = c.post("/ask", json={"question": "Sinov?", "db": "qdrant"}).json()
    assert fake.calls[0]["config"].system_instruction == SYSTEM_PROMPT
    assert "[130-modda]" in fake.calls[0]["contents"]
    assert body["answer"] == "Sinov 3 oy (130-modda). Yana."
    assert [s["cited"] for s in body["sources"]] == [True, False]


@pytest.mark.parametrize("text", ["Maʼlumot topilmadi.", "Sinov uch oy, manbasiz."])
def test_gemini_not_found_and_uncited_answers_are_strict(text) -> None:
    with client_with(FakeGenAI(response(text))) as c:
        body = c.post("/ask", json={"question": "q", "db": "milvus"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["sources"] == []


def test_gemini_failure_is_502() -> None:
    with client_with(FakeGenAI(response(finish=types.FinishReason.SAFETY))) as c:
        r = c.post("/ask", json={"question": "q", "db": "qdrant"})
    assert r.status_code == 502
    assert r.json()["error"] == "llm_error"


def test_health_shows_active_provider_and_key_state() -> None:
    with client_with(FakeGenAI(response())) as c:
        llm = c.get("/health").json()["llm"]
    assert llm == {"provider": "gemini", "model": "gemini-2.5-flash",
                   "api_key_env": "GEMINI_API_KEY", "configured": True}  # fmt: skip
    with client_with(None, gemini_api_key="") as c:
        assert c.get("/health").json()["llm"]["configured"] is False
        r = c.post("/ask", json={"question": "q", "db": "qdrant"})
    assert r.status_code == 503
    assert "GEMINI_API_KEY is not set" in r.json()["message"]


def test_model_defaults_follow_the_provider() -> None:
    assert Settings(_env_file=None, llm_provider="gemini", llm_model="").llm_model == (
        "gemini-2.5-flash"
    )
    assert Settings(_env_file=None, llm_provider="anthropic", llm_model="").llm_model == (
        "claude-sonnet-5-5"
    )
    assert Settings(_env_file=None, llm_provider="anthropic", llm_model="x").llm_model == "x"
