import os
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for LLM providers. Implementations must handle structured output."""

    def complete(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
    ) -> BaseModel:
        """Send messages to the LLM and return a parsed response."""
        ...


def create_provider(provider_name: str | None = None, model: str | None = None) -> LLMProvider:
    """Create an LLM provider based on name or auto-detect from environment."""
    if provider_name is None:
        if os.getenv("ANTHROPIC_API_KEY"):
            provider_name = "claude"
        elif os.getenv("OPENAI_API_KEY"):
            provider_name = "openai"
        else:
            provider_name = "mock"

    if provider_name == "claude":
        from .claude_provider import ClaudeProvider
        return ClaudeProvider(model=model or "claude-sonnet-4-6-20250514")
    elif provider_name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(model=model or "gpt-4o-mini")
    elif provider_name == "ollama":
        from .ollama_provider import OllamaProvider
        return OllamaProvider(model=model or "qwen2.5:32b")
    elif provider_name == "mock":
        from .mock_provider import MockProvider
        return MockProvider(model=model or "mock")
    else:
        raise ValueError(f"Unknown provider: {provider_name}")
