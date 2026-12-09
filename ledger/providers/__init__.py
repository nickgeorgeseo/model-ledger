"""Provider adapters, one module per vendor. Add a vendor by subclassing Provider and registering it here."""

from __future__ import annotations

from .anthropic import AnthropicProvider
from .base import CallParams, Provider, ProviderError, ProviderResult, SentParams
from .claude_code import ClaudeCodeProvider
from .deepseek import DeepSeekProvider
from .fake import FakeProvider
from .google import GoogleProvider
from .local import LocalProvider
from .mistral import MistralProvider
from .openai import OpenAIProvider
from .openrouter import OpenRouterProvider
from .xai import XAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "xai": XAIProvider,
    "google": GoogleProvider,
    "mistral": MistralProvider,
    "deepseek": DeepSeekProvider,
    "openrouter": OpenRouterProvider,
    "fake": FakeProvider,
    "local": LocalProvider,
    "claude_code": ClaudeCodeProvider,  # `ledger watch` only: your own Claude subscription
}


def provider_class(name: str) -> type[Provider]:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ValueError(f"no adapter for provider '{name}'; known: {', '.join(PROVIDERS)}") from None


__all__ = [
    "PROVIDERS",
    "CallParams",
    "Provider",
    "ProviderError",
    "ProviderResult",
    "SentParams",
    "provider_class",
]
