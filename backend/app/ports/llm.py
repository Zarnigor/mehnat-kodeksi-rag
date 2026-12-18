"""LLM port: a provider-agnostic text completion interface."""

from typing import Protocol


class LLMError(RuntimeError):
    """The LLM provider failed or declined to answer."""


class LLMClient(Protocol):
    """Minimal chat interface used by the RAG service."""

    model: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's text reply; raise LLMError on any provider failure."""
        ...
