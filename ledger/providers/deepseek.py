"""DeepSeek adapter. The DeepSeek API is OpenAI-compatible; system_fingerprint is recorded for drift."""

from __future__ import annotations

from .openai_compat import OpenAICompatProvider


class DeepSeekProvider(OpenAICompatProvider):
    name = "deepseek"
    env_var = "DEEPSEEK_API_KEY"
    default_base_url = "https://api.deepseek.com"
