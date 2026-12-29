"""Provider reliability controls."""

import asyncio
import time
from dataclasses import dataclass
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half-open"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 30
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    opened_at: float | None = None
    _probe_in_flight: bool = False

    def allow(self, now: float | None = None) -> bool:
        current = now if now is not None else time.monotonic()
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.opened_at is None or current - self.opened_at < self.recovery_timeout_seconds:
                return False
            if self._probe_in_flight:
                return False
            self.state = CircuitState.HALF_OPEN
            self._probe_in_flight = True
        return True

    def success(self) -> None:
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.opened_at = None
        self._probe_in_flight = False

    def failure(self, now: float | None = None) -> None:
        self._probe_in_flight = False
        self.failures += 1
        if self.failures >= self.failure_threshold or self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            self.opened_at = now if now is not None else time.monotonic()


class ProviderCircuitRegistry:
    def __init__(self, failure_threshold: int = 3, recovery_timeout_seconds: float = 30) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = asyncio.Lock()

    async def breaker(self, provider: str) -> CircuitBreaker:
        async with self._lock:
            return self._breakers.setdefault(
                provider,
                CircuitBreaker(self.failure_threshold, self.recovery_timeout_seconds),
            )

    async def allow(self, provider: str) -> bool:
        return (await self.breaker(provider)).allow()

    async def success(self, provider: str) -> None:
        (await self.breaker(provider)).success()

    async def failure(self, provider: str) -> None:
        (await self.breaker(provider)).failure()

    async def snapshot(self) -> dict[str, str]:
        async with self._lock:
            return {provider: breaker.state.value for provider, breaker in self._breakers.items()}
