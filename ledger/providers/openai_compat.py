"""Shared adapter for OpenAI-compatible Chat Completions APIs (OpenAI, xAI, Mistral, DeepSeek, OpenRouter)."""

from __future__ import annotations

from typing import Any

from ..config import ModelSpec
from .base import CallParams, Provider, ProviderResult, SentParams


class OpenAICompatProvider(Provider):
    path = "/chat/completions"
    token_param = "max_tokens"

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def build_request(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[str, dict[str, str], dict[str, Any], SentParams]:
        sent = self.sent_params(model, params)
        messages = []
        if params.system_prompt:
            messages.append({"role": "system", "content": params.system_prompt})
        messages.append({"role": "user", "content": prompt})
        token_param = model.params.get("token_param", self.token_param)
        body: dict[str, Any] = {"model": model.model_name, "messages": messages, token_param: sent.max_tokens}
        if sent.temperature is not None:
            body["temperature"] = sent.temperature
        body.update(sent.extra)
        return self.base_url + self.path, self.headers(), body, sent

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        choices = data.get("choices") or []
        text: str | None = None
        finish = None
        if choices:
            ch = choices[0]
            msg = ch.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):  # e.g. Mistral returns thinking and text chunks; keep only text
                content = "".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type", "text") == "text"
                )
            text = content
            if not text and msg.get("refusal"):
                text = msg["refusal"]
            finish = ch.get("finish_reason")
        usage_raw = data.get("usage") or {}
        details = usage_raw.get("completion_tokens_details") or {}
        usage = {
            "input_tokens": usage_raw.get("prompt_tokens"),
            "output_tokens": usage_raw.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "total_tokens": usage_raw.get("total_tokens"),
        }
        status = "ok" if text else "empty"
        return ProviderResult(
            text=text,
            returned_model=data.get("model"),
            finish_reason=finish,
            usage=usage,
            raw=data,
            status=status,
            fingerprint=data.get("system_fingerprint"),
            serving_provider=data.get("provider"),
            response_id=data.get("id"),
        )
