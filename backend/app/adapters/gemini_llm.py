"""Google Gemini implementation of the LLMClient port (official google-genai SDK)."""

from typing import Any

import httpx
import httpx2
from google import genai
from google.genai import errors, types

from app.core.config import Settings
from app.ports.llm import LLMError

# Finish reasons meaning the model declined or was stopped by a policy filter.
_DECLINED = {
    types.FinishReason.SAFETY,
    types.FinishReason.RECITATION,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
    types.FinishReason.MODEL_ARMOR,
}


class GeminiLLM:
    """Calls Gemini's generate_content (model, key and limits come from settings)."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        """Create the client; the key is read from settings (.env). `client` is for tests."""
        self.model = settings.llm_model
        self._s = settings
        self._client = client or genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=120_000),  # milliseconds
        )

    def complete(self, system: str, user: str) -> str:
        """Send the system instruction + user prompt and return the answer text."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self._s.llm_max_tokens,
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=user, config=config
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini {exc.code}: {exc.message or exc}") from exc
        except (httpx.HTTPError, httpx2.HTTPError) as exc:
            raise LLMError(f"Gemini connection error: {type(exc).__name__}: {exc}") from exc

        feedback = resp.prompt_feedback
        if feedback is not None and feedback.block_reason:
            raise LLMError(f"Gemini blocked the prompt ({feedback.block_reason})")
        if not resp.candidates:
            raise LLMError("Gemini returned no candidates")
        finish = resp.candidates[0].finish_reason
        if finish in _DECLINED:
            raise LLMError(f"Gemini declined to answer ({finish})")
        if finish == types.FinishReason.MAX_TOKENS:
            raise LLMError("the answer was cut off (max_output_tokens reached)")
        return resp.text or ""
