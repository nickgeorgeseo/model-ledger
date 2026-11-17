"""OpenRouter adapter: a catch-all for models without a dedicated adapter (e.g. Meta Llama).

OpenRouter forwards to an upstream host. The host that served each call is recorded as
serving_provider, and a model entry can pin hosts with params.extra.provider, e.g.
    params: {extra: {provider: {order: ["together"], allow_fallbacks: false}}}
"""

from __future__ import annotations

from .openai_compat import OpenAICompatProvider


class OpenRouterProvider(OpenAICompatProvider):
    name = "openrouter"
    env_var = "OPENROUTER_API_KEY"
    default_base_url = "https://openrouter.ai/api/v1"

    def headers(self) -> dict[str, str]:
        h = super().headers()
        h["X-Title"] = "Model Ledger"
        return h
