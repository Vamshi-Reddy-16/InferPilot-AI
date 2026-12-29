import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from inferpilot.cache import CacheManager
from inferpilot.config import Settings
from inferpilot.gateway import InferenceGateway
from inferpilot.models import (
    ChatCompletionRequest,
    ChatMessage,
    InferenceResult,
    ModelCapability,
    TokenUsage,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError, normalize_error
from inferpilot.providers.gemini import GeminiProvider
from inferpilot.providers.openai import OpenAIProvider
from inferpilot.registry import ModelRegistry
from inferpilot.telemetry import TelemetryStore


class FakeProvider(InferenceProvider):
    def __init__(self, name: str, model: str, failures: int = 0) -> None:
        self._name = name
        self._model = model
        self.failures = failures
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> list[ModelCapability]:
        return [
            ModelCapability(
                model_id=self._model,
                provider=self._name,
                context_window=4096,
                input_cost_per_million=0.1,
                output_cost_per_million=0.1,
                quality_score=0.5,
                latency_ms=1,
            )
        ]

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult:
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise ProviderError("temporary failure", "server", transient=True)
        return InferenceResult(
            response={
                "id": request_id,
                "model": model,
                "provider": self.name,
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "mock_response": False,
            },
            usage=TokenUsage(input_tokens=1, output_tokens=1, total_tokens=2, source="provider"),
            total_latency_ms=1,
        )


@pytest.mark.asyncio
async def test_openai_response_parsing_and_missing_usage() -> None:
    provider = OpenAIProvider("secret", None, ["configured-model"])

    async def create(**_: object) -> object:
        return SimpleNamespace(
            id="completion-1",
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="hello"), finish_reason="stop")
            ],
            usage=None,
        )

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = await provider.complete(
        "configured-model", [ChatMessage(role="user", content="hi")], 10, 1, "req-1"
    )
    assert result.response.choices[0]["message"] == {"role": "assistant", "content": "hello"}
    assert result.usage.source == "unavailable"


@pytest.mark.asyncio
async def test_gemini_stream_consumes_async_iterator_with_timeout() -> None:
    provider = GeminiProvider("secret", ["gemini-test"])

    async def stream(**_: object) -> AsyncIterator[object]:
        yield SimpleNamespace(text="hello ")
        yield SimpleNamespace(text="world")

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=stream))
    )
    chunks = [
        chunk
        async for chunk in provider.stream(
            "gemini-test", [ChatMessage(role="user", content="hi")], 10, 1, "req-1"
        )
    ]
    assert "".join(chunks) == "hello world"


def test_error_classification() -> None:
    assert normalize_error(SimpleNamespace(status_code=401)).classification == "authentication"
    assert normalize_error(SimpleNamespace(status_code=429)).transient is True
    assert normalize_error(SimpleNamespace(status="UNAVAILABLE")).classification == "server"
    assert normalize_error(SimpleNamespace(code=503)).transient is True


@pytest.mark.asyncio
async def test_retry_fallback_and_telemetry_persistence() -> None:
    with TemporaryDirectory() as directory:
        telemetry = TelemetryStore(str(Path(directory) / "events.sqlite"))
        first = FakeProvider("first", "first-model", failures=10)
        second = FakeProvider("second", "second-model")
        registry = ModelRegistry([first, second])
        settings = Settings(
            telemetry_db_path=str(Path(directory) / "events.sqlite"),
            max_retries=1,
            retry_base_delay_seconds=0,
        )
        gateway = InferenceGateway([first, second], registry, telemetry, settings)
        request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])
        request_id, result, route = await gateway.complete(request)
        assert result.response.provider == "second"
        assert request_id
        trace = await telemetry.get_request(request_id)
        assert trace is not None
        assert len(trace["attempts"]) >= 2
        assert "hello" not in str(trace)
        assert route.selected_model == "first-model"


@pytest.mark.asyncio
async def test_concurrent_requests_and_summary() -> None:
    with TemporaryDirectory() as directory:
        telemetry = TelemetryStore(str(Path(directory) / "events.sqlite"))
        provider = FakeProvider("mock-live", "model")
        registry = ModelRegistry([provider])
        gateway = InferenceGateway(
            [provider],
            registry,
            telemetry,
            Settings(telemetry_db_path=str(Path(directory) / "events.sqlite")),
        )
        request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="parallel")])
        results = await asyncio.gather(*(gateway.complete(request) for _ in range(5)))
        assert len({item[0] for item in results}) == 5
        assert (await telemetry.summary())["requests"] == 5


@pytest.mark.asyncio
async def test_exact_cache_avoids_duplicate_provider_call() -> None:
    with TemporaryDirectory() as directory:
        provider = FakeProvider("cached", "cached-model")
        telemetry = TelemetryStore(str(Path(directory) / "events.sqlite"))
        settings = Settings(
            telemetry_db_path=str(Path(directory) / "events.sqlite"),
            enable_exact_cache=True,
        )
        gateway = InferenceGateway(
            [provider],
            ModelRegistry([provider]),
            telemetry,
            settings,
            CacheManager(ttl_seconds=60),
        )
        request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="cached")])
        first = await gateway.complete(request)
        second = await gateway.complete(request)
        assert provider.calls == 1
        assert first[1].response.metadata["cache"] == {"hit": False}
        assert second[1].response.metadata["cache"] == {"hit": True, "semantic": False}
