"""Deterministic offline providers; outputs are not model-performance measurements."""

import time
from collections.abc import AsyncIterator
from typing import Any, cast

from inferpilot.models import (
    ChatCompletionResponse,
    ChatMessage,
    InferenceResult,
    ModelCapability,
    TokenUsage,
)
from inferpilot.providers.base import InferenceProvider


class MockProvider(InferenceProvider):
    def __init__(self, provider_name: str, model_specs: list[ModelCapability]) -> None:
        self._name = provider_name
        self._model_specs = model_specs

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> list[ModelCapability]:
        return list(self._model_specs)

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult:
        started = time.perf_counter()
        user_text = next(
            (message.content for message in reversed(messages) if message.role == "user"), ""
        )
        content = f"[mock:{self._name}/{model}] Received {len(user_text)} characters."
        input_tokens = sum(len(message.content.split()) for message in messages)
        response = ChatCompletionResponse(
            id="mock-completion",
            model=model,
            provider=self._name,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            usage={
                "prompt_tokens": input_tokens,
                "completion_tokens": min(len(content.split()), max_output_tokens),
                "total_tokens": input_tokens + len(content.split()),
            },
        )
        output_tokens = min(len(content.split()), max_output_tokens)
        return InferenceResult(
            response=response,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                source="provider",
            ),
            total_latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> AsyncIterator[str]:
        result = await self.complete(
            model, messages, max_output_tokens, timeout_seconds, request_id
        )
        choice = cast(dict[str, Any], result.response.choices[0])
        message = cast(dict[str, Any], choice["message"])
        yield str(message["content"])


def default_providers() -> list[InferenceProvider]:
    return [
        MockProvider(
            "mock",
            [
                ModelCapability(
                    model_id="mock-small",
                    provider="mock",
                    context_window=4096,
                    input_cost_per_million=0.10,
                    output_cost_per_million=0.20,
                    quality_score=0.62,
                    latency_ms=120,
                ),
                ModelCapability(
                    model_id="mock-large",
                    provider="mock",
                    context_window=16384,
                    input_cost_per_million=1.00,
                    output_cost_per_million=2.00,
                    quality_score=0.90,
                    latency_ms=420,
                ),
            ],
        )
    ]
