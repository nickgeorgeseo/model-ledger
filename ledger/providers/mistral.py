"""Mistral adapter. The Mistral chat API is OpenAI-compatible."""

from __future__ import annotations

from .openai_compat import OpenAICompatProvider


class MistralProvider(OpenAICompatProvider):
    name = "mistral"
    env_var = "MISTRAL_API_KEY"
    default_base_url = "https://api.mistral.ai/v1"
