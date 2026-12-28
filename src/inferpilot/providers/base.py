"""Provider interfaces."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from inferpilot.models import (
    ChatMessage,
    InferenceResult,
    ModelCapability,
    ProviderStatus,
)
from inferpilot.providers.errors import ProviderError


class InferenceProvider(ABC):
    """Stable provider contract for Gemini, OpenAI-compatible, and Ollama adapters."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def capabilities(self) -> list[ModelCapability]: ...

    def configured(self) -> bool:
        return True

    @abstractmethod
    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult: ...

    async def discover(self) -> list[ModelCapability]:
        return self.capabilities()

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> AsyncIterator[str]:
        if False:
            yield ""
        raise ProviderError("streaming is not supported by this provider", "stream_unsupported")

    async def status(self) -> ProviderStatus:
        if not self.configured():
            return ProviderStatus(provider=self.name, status="unconfigured", configured=False)
        try:
            discovered = await self.discover()
            return ProviderStatus(
                provider=self.name,
                status="healthy",
                configured=True,
                discovered_models=len(discovered),
            )
        except Exception as exc:
            return ProviderStatus(
                provider=self.name,
                status="unavailable",
                configured=True,
                detail=type(exc).__name__,
            )
