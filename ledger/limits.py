"""Per-provider rate limiting and the global cost cap."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


class RateLimiter:
    """At most `concurrency` requests in flight and at most `rpm` request starts per minute."""

    def __init__(self, rpm: float, concurrency: int):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.sem = asyncio.Semaphore(max(1, int(concurrency)))
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def __aenter__(self) -> RateLimiter:
        await self.sem.acquire()
        try:
            async with self._lock:
                now = time.monotonic()
                wait = self._next - now
                self._next = max(now, self._next) + self.interval
            if wait > 0:
                await asyncio.sleep(wait)
        except BaseException:
            self.sem.release()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.sem.release()


@dataclass
class CostTracker:
    """Tracks spend from reported token usage. Calls reserve their estimated cost before sending, so
    concurrent calls cannot jointly overshoot the cap by more than one call's estimate error."""

    cap_usd: float
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    exhausted: bool = False
    history: list[float] = field(default_factory=list)

    def reserve(self, estimate: float) -> bool:
        if self.exhausted:
            return False
        if self.spent_usd + self.reserved_usd + estimate > self.cap_usd:
            self.exhausted = True
            return False
        self.reserved_usd += estimate
        return True

    def settle(self, estimate: float, actual: float) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - estimate)
        self.spent_usd += actual
        self.history.append(actual)


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return max(1, int(len(text) / chars_per_token) + 8)  # +8 for chat formatting overhead
