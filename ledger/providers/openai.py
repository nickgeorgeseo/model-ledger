"""OpenAI Chat Completions adapter. Uses max_completion_tokens, which current OpenAI models require."""

from __future__ import annotations

from .openai_compat import OpenAICompatProvider


class OpenAIProvider(OpenAICompatProvider):
    name = "openai"
    env_var = "OPENAI_API_KEY"
    default_base_url = "https://api.openai.com/v1"
    token_param = "max_completion_tokens"
