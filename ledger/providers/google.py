"""Google Gemini API (generateContent) adapter."""

from __future__ import annotations

import os
from typing import Any

from ..config import ModelSpec
from .base import CallParams, Provider, ProviderResult, SentParams


class GoogleProvider(Provider):
    name = "google"
    env_var = "GEMINI_API_KEY"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"

    @classmethod
    def api_key_from_env(cls) -> str | None:
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def build_request(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[str, dict[str, str], dict[str, Any], SentParams]:
        sent = self.sent_params(model, params)
        gen: dict[str, Any] = {"maxOutputTokens": sent.max_tokens}
        if sent.temperature is not None:
            gen["temperature"] = sent.temperature
        extra = dict(sent.extra)
        gen.update(extra.pop("generationConfig", {}) or {})
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen,
        }
        if params.system_prompt:
            body["systemInstruction"] = {"parts": [{"text": params.system_prompt}]}
        body.update(extra)
        url = f"{self.base_url}/models/{model.model_name}:generateContent"
        headers = {"x-goog-api-key": self.api_key or "", "Content-Type": "application/json"}
        return url, headers, body, sent

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        cands = data.get("candidates") or []
        u = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": u.get("promptTokenCount"),
            "output_tokens": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
            if u
            else None,
            "reasoning_tokens": u.get("thoughtsTokenCount"),
            "total_tokens": u.get("totalTokenCount"),
        }
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if not cands:
            return ProviderResult(
                text=None,
                returned_model=data.get("modelVersion"),
                finish_reason=f"prompt_blocked:{block}" if block else None,
                usage=usage,
                raw=data,
                status="blocked" if block else "empty",
                response_id=data.get("responseId"),
            )
        c = cands[0]
        parts = (c.get("content") or {}).get("parts") or []
        # Thought-summary parts are not the answer; they stay in raw_api_response.
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        finish = c.get("finishReason")
        status = (
            "ok"
            if text
            else (
                "blocked"
                if finish in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}
                else "empty"
            )
        )
        return ProviderResult(
            text=text or None,
            returned_model=data.get("modelVersion"),
            finish_reason=finish,
            usage=usage,
            raw=data,
            status=status,
            response_id=data.get("responseId"),
        )
