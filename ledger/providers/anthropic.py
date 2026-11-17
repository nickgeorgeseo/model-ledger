"""Anthropic Messages API adapter."""

from __future__ import annotations

from typing import Any

from ..config import ModelSpec
from .base import CallParams, Provider, ProviderResult, SentParams

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(Provider):
    name = "anthropic"
    env_var = "ANTHROPIC_API_KEY"
    default_base_url = "https://api.anthropic.com"

    def build_request(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[str, dict[str, str], dict[str, Any], SentParams]:
        sent = self.sent_params(model, params)
        body: dict[str, Any] = {
            "model": model.model_name,
            "max_tokens": sent.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if sent.temperature is not None:
            body["temperature"] = sent.temperature
        if params.system_prompt:
            body["system"] = params.system_prompt
        body.update(sent.extra)
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": str(model.params.get("anthropic_version", ANTHROPIC_VERSION)),
            "content-type": "application/json",
        }
        return self.base_url + "/v1/messages", headers, body, sent

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        blocks = data.get("content") or []
        # Only text blocks are the answer; thinking blocks stay in raw_api_response.
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        u = data.get("usage") or {}
        inp = u.get("input_tokens")
        out = u.get("output_tokens")
        usage = {
            "input_tokens": inp,
            "output_tokens": out,
            "reasoning_tokens": None,
            "total_tokens": (inp or 0) + (out or 0) if inp is not None or out is not None else None,
        }
        return ProviderResult(
            text=text or None,
            returned_model=data.get("model"),
            finish_reason=data.get("stop_reason"),
            usage=usage,
            raw=data,
            status="ok" if text else "empty",
            response_id=data.get("id"),
        )
