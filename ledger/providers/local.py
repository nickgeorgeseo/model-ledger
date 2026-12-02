"""Local models served by Ollama on the maintainer's machine: no API key, no cost.

Calls go to Ollama's OpenAI-compatible endpoint (default http://localhost:11434/v1; set `base_url` on
a model entry to use another host). A local tag such as `llama3.1:latest` can be re-pointed by
`ollama pull`, so every record also names the exact weights and runtime. Once per run the adapter asks
Ollama for each model's weights digest and for its own version, and records

    returned_model_version = "<tag>@sha256:<digest>"
    returned_fingerprint   = "ollama <version>"

A change of weights or of the runtime therefore shows up in drift the same way as a provider's silent
model update. A model that is not installed is an error, never a call to some other model.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from ..config import ModelSpec
from .base import CallParams, ProviderError, ProviderResult, SentParams
from .openai_compat import OpenAICompatProvider


class LocalProvider(OpenAICompatProvider):
    name = "local"
    env_var = ""
    default_base_url = "http://localhost:11434/v1"

    def __init__(self, api_key: str | None, client: httpx.AsyncClient, base_url: str | None = None):
        super().__init__(api_key, client, base_url)
        self._identity: dict[str, tuple[str, str]] = {}
        self._lock = asyncio.Lock()

    def headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    @property
    def native_url(self) -> str:
        """Ollama's own API root (the OpenAI-compatible one lives under /v1)."""
        return self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url

    async def _get(self, path: str) -> dict[str, Any]:
        try:
            resp = await self.client.get(self.native_url + path)
        except httpx.TransportError as e:
            raise ProviderError(
                f"Ollama is not reachable at {self.native_url} ({type(e).__name__}); start it with `ollama serve`",
                retryable=True,
                kind="network",
            ) from None
        if resp.status_code >= 400:
            raise ProviderError(
                f"Ollama {path}: HTTP {resp.status_code}", status_code=resp.status_code, kind="http"
            )
        return resp.json()

    async def identity(self, model_name: str) -> tuple[str, str]:
        """(weights digest, Ollama version) for an installed model, looked up once per run."""
        async with self._lock:
            if model_name not in self._identity:
                tags = await self._get("/api/tags")
                digest = next(
                    (
                        m.get("digest")
                        for m in tags.get("models", [])
                        if model_name in (m.get("name"), m.get("model"))
                    ),
                    None,
                )
                if not digest:
                    raise ProviderError(
                        f"model '{model_name}' is not installed in Ollama (run `ollama pull {model_name}`)",
                        kind="http",
                        status_code=404,
                    )
                version = (await self._get("/api/version")).get("version") or "unknown"
                self._identity[model_name] = (digest, version)
            return self._identity[model_name]

    async def complete(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[ProviderResult, SentParams]:
        digest, version = await self.identity(model.model_name)
        result, sent = await super().complete(model, prompt, params)
        result.returned_model = f"{result.returned_model or model.model_name}@sha256:{digest}"
        result.fingerprint = f"ollama {version}"
        return result, sent
