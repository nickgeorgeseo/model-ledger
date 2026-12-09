"""One model call with rate limiting, cost reservation, and retries. Shared by the runner and the judge panel."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ModelSpec, rate_limit_for
from .limits import CostTracker, RateLimiter
from .providers import CallParams, Provider, ProviderError, ProviderResult, SentParams, provider_class
from .util import utc_now_iso

# Failures every later call would hit too (a subscription's usage limit, a lost sign-in): the first one is
# recorded, then the run stops instead of recording the same error for every remaining call.
STOP_ON_ERROR_KIND = {"quota": "usage_limit", "auth": "auth"}


@dataclass
class CallOutcome:
    timestamp: str
    result: ProviderResult | None
    error: ProviderError | None
    sent: SentParams
    latency_ms: int | None
    retries: int
    cost_usd: float

    @property
    def status(self) -> str:
        if self.error is not None:
            return "timeout" if self.error.kind == "timeout" else "error"
        return self.result.status if self.result else "error"


def backoff_delay(attempt: int, run_cfg: dict[str, Any], retry_after: float | None) -> float:
    b = run_cfg.get("backoff", {})
    base = float(b.get("base_s", 2.0))
    cap = float(b.get("max_s", 60.0))
    delay = min(cap, base * (2**attempt)) * (0.5 + random.random())
    if retry_after is not None:
        delay = max(delay, min(retry_after, cap * 2))
    return delay


class CallPool:
    """Holds one provider instance and one rate limiter per provider for the life of an httpx client."""

    def __init__(self, client: httpx.AsyncClient, run_cfg: dict[str, Any], tracker: CostTracker):
        self.client = client
        self.run_cfg = run_cfg
        self.tracker = tracker
        self.stop = asyncio.Event()
        self.stop_reason: str | None = None
        self._providers: dict[tuple[str, str | None], Provider] = {}
        self._limiters: dict[str, RateLimiter] = {}

    def provider(self, model: ModelSpec) -> Provider:
        k = (model.provider, model.base_url)
        if k not in self._providers:
            cls = provider_class(model.provider)
            self._providers[k] = cls(cls.api_key_from_env(), self.client, model.base_url)
        return self._providers[k]

    def limiter(self, model: ModelSpec) -> RateLimiter:
        if model.provider not in self._limiters:
            rl = rate_limit_for(self.run_cfg, model.provider)
            self._limiters[model.provider] = RateLimiter(rl.get("rpm", 30), rl.get("concurrency", 3))
        return self._limiters[model.provider]

    async def call(
        self, model: ModelSpec, prompt: str, params: CallParams, estimate_usd: float
    ) -> CallOutcome | None:
        """Returns None if the call was not made because the cost cap was reached (or the pool was stopped)."""
        if self.stop.is_set():
            return None
        prov = self.provider(model)
        limiter = self.limiter(model)
        max_retries = int(self.run_cfg.get("max_retries", 5))
        result: ProviderResult | None = None
        err: ProviderError | None = None
        sent = prov.sent_params(model, params)
        latency_ms: int | None = None
        timestamp = utc_now_iso()
        retries = 0
        reserved = False
        for attempt in range(max_retries + 1):
            async with limiter:
                if not reserved:
                    if self.stop.is_set():
                        return None
                    if not self.tracker.reserve(estimate_usd):
                        self.stop_reason = "cost_cap"
                        self.stop.set()
                        return None
                    reserved = True
                timestamp = utc_now_iso()
                t0 = time.monotonic()
                try:
                    result, sent = await prov.complete(model, prompt, params)
                    err = None
                except ProviderError as e:
                    result, err = None, e
                except Exception as e:  # an adapter bug must not lose the call
                    result = None
                    err = ProviderError(
                        f"adapter exception: {type(e).__name__}: {e}", kind="adapter_exception"
                    )
                latency_ms = int((time.monotonic() - t0) * 1000)
            if err is None or not err.retryable or attempt == max_retries:
                break
            retries += 1
            await asyncio.sleep(backoff_delay(attempt, self.run_cfg, err.retry_after))
        if err is not None and err.kind in STOP_ON_ERROR_KIND and not self.stop.is_set():
            self.stop_reason = STOP_ON_ERROR_KIND[err.kind]
            self.stop.set()
        actual = 0.0
        if result and model.pricing:
            u = result.usage or {}
            actual = model.pricing.cost(int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0))
        self.tracker.settle(estimate_usd, actual)
        return CallOutcome(timestamp, result, err, sent, latency_ms, retries, actual)


async def gather_or_cancel(coros) -> None:
    """Run coroutines concurrently; if one raises (or we are interrupted), cancel the rest before re-raising,
    so nothing writes to the chain after it is closed."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
