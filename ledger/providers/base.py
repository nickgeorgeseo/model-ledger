"""Provider adapter interface.

An adapter turns (model, prompt, params) into one HTTP request and parses the response into a
ProviderResult. Adapters never log or return credentials. Every call is a fresh, single-turn
conversation; nothing is carried between calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import ModelSpec


@dataclass
class CallParams:
    temperature: float | None
    max_tokens: int
    system_prompt: str | None = None


@dataclass
class ProviderResult:
    text: str | None
    returned_model: str | None
    finish_reason: str | None
    usage: dict[str, Any]
    raw: dict[str, Any] | None
    status: str = "ok"  # ok | empty | blocked
    fingerprint: str | None = None
    serving_provider: str | None = None
    response_id: str | None = None


@dataclass
class SentParams:
    """The parameters actually sent, recorded verbatim on every record."""

    temperature: float | None
    max_tokens: int
    system_prompt: str | None
    temperature_supported: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system_prompt": self.system_prompt,
            "temperature_supported": self.temperature_supported,
            "extra": self.extra,
        }


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        kind: str = "error",
        body: Any = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.kind = kind  # error | timeout | network | http
        self.body = body
        self.retry_after = retry_after

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "message": self.message[:2000],
            "status_code": self.status_code,
            "retryable": self.retryable,
            "body": self.body,
        }


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def _retry_after(resp: httpx.Response) -> float | None:
    v = resp.headers.get("retry-after")
    if not v:
        return None
    try:
        return max(0.0, float(v))
    except ValueError:
        return None


class Provider:
    name: str = "base"
    env_var: str = ""
    default_base_url: str = ""

    def __init__(self, api_key: str | None, client: httpx.AsyncClient, base_url: str | None = None):
        self.api_key = api_key
        self.client = client
        self.base_url = (base_url or self.default_base_url).rstrip("/")

    @classmethod
    def api_key_from_env(cls) -> str | None:
        return os.environ.get(cls.env_var) if cls.env_var else None

    # --- to implement -------------------------------------------------------------------------
    def build_request(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[str, dict[str, str], dict[str, Any], SentParams]:
        raise NotImplementedError

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        raise NotImplementedError

    # --- shared -------------------------------------------------------------------------------
    def sent_params(self, model: ModelSpec, params: CallParams) -> SentParams:
        supported = model.supports_temperature
        return SentParams(
            temperature=params.temperature if supported else None,
            max_tokens=int(model.params.get("max_tokens", params.max_tokens)),
            system_prompt=params.system_prompt,
            temperature_supported=supported,
            extra=model.extra_params,
        )

    async def complete(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[ProviderResult, SentParams]:
        url, headers, body, sent = self.build_request(model, prompt, params)
        try:
            resp = await self.client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as e:
            raise ProviderError(f"timeout: {type(e).__name__}", retryable=True, kind="timeout") from None
        except httpx.TransportError as e:
            raise ProviderError(
                f"network error: {type(e).__name__}: {e}", retryable=True, kind="network"
            ) from None
        if resp.status_code >= 400:
            try:
                err_body: Any = resp.json()
            except ValueError:
                err_body = resp.text[:4000]
            raise ProviderError(
                f"HTTP {resp.status_code}",
                status_code=resp.status_code,
                retryable=resp.status_code in RETRYABLE_STATUS,
                kind="http",
                body=err_body,
                retry_after=_retry_after(resp),
            )
        try:
            data = resp.json()
        except ValueError:
            raise ProviderError(
                "response was not JSON", status_code=resp.status_code, retryable=True, body=resp.text[:4000]
            ) from None
        return self.parse_response(data), sent
