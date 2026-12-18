from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from app.adapters.anthropic_llm import AnthropicLLM
from app.core.config import Settings
from app.ports.llm import LLMError


def reply(stop: str = "end_turn", text: str = "Javob") -> SimpleNamespace:
    blocks = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(stop_reason=stop, content=blocks)


def make(monkeypatch, result=None, error=None, **overrides) -> tuple[AnthropicLLM, dict]:
    settings = Settings(_env_file=None, anthropic_api_key="test-key", **overrides)
    llm = AnthropicLLM(settings)
    seen: dict = {}

    def create(**kwargs):
        seen.update(kwargs)
        if error:
            raise error
        return result

    monkeypatch.setattr(llm._client.beta.messages, "create", create)
    return llm, seen


def test_request_uses_configured_model_effort_and_fallbacks(monkeypatch) -> None:
    llm, seen = make(monkeypatch, reply(), llm_model="my-model")
    assert llm.complete("SYS", "USER") == "Javob"
    assert seen["model"] == "my-model"
    assert seen["system"] == "SYS"
    assert seen["messages"] == [{"role": "user", "content": "USER"}]
    assert seen["output_config"] == {"effort": "low"}
    assert seen["fallbacks"] == "default"
    assert "temperature" not in seen


def test_effort_and_fallbacks_can_be_disabled(monkeypatch) -> None:
    llm, seen = make(monkeypatch, reply(), llm_effort="", llm_fallbacks=False)
    llm.complete("s", "u")
    assert "output_config" not in seen and "fallbacks" not in seen and "betas" not in seen


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reasons_raise(monkeypatch, stop) -> None:
    llm, _ = make(monkeypatch, reply(stop=stop))
    with pytest.raises(LLMError):
        llm.complete("s", "u")


def test_api_errors_become_llm_errors(monkeypatch) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.APIConnectionError(request=request)
    llm, _ = make(monkeypatch, error=err)
    with pytest.raises(LLMError, match="APIConnectionError"):
        llm.complete("s", "u")
