"""xAI (Grok) adapter. The xAI API is OpenAI-compatible."""

from __future__ import annotations

from .openai_compat import OpenAICompatProvider


class XAIProvider(OpenAICompatProvider):
    name = "xai"
    env_var = "XAI_API_KEY"
    default_base_url = "https://api.x.ai/v1"
    token_param = "max_completion_tokens"  # max_tokens is deprecated on xAI
