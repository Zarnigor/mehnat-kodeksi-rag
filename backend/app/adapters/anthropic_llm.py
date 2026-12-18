"""Anthropic implementation of the LLMClient port."""

import anthropic

from app.core.config import Settings
from app.ports.llm import LLMError


class AnthropicLLM:
    """Calls the Anthropic Messages API (model, key and options come from settings)."""

    def __init__(self, settings: Settings) -> None:
        """Create the client; the key is read from settings (.env), never hardcoded."""
        self.model = settings.llm_model
        self._s = settings
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=120.0)

    def complete(self, system: str, user: str) -> str:
        """Send one system + user prompt and return the concatenated text blocks."""
        kwargs: dict = {}
        if self._s.llm_effort:
            kwargs["output_config"] = {"effort": self._s.llm_effort}
        if self._s.llm_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self._s.llm_max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                **kwargs,
            )
        except anthropic.APIError as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if resp.stop_reason == "refusal":
            raise LLMError("the model declined to answer this request")
        if resp.stop_reason == "max_tokens":
            raise LLMError("the answer was cut off (max_tokens reached)")
        return "".join(b.text for b in resp.content if b.type == "text")
