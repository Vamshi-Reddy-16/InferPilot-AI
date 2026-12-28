"""Async OpenAI and OpenAI-compatible provider adapter."""

import asyncio
import time
from collections.abc import AsyncIterator
from datetime import date
from typing import Any, Optional

from inferpilot.models import (
    ChatCompletionResponse,
    ChatMessage,
    InferenceResult,
    ModelCapability,
    TokenUsage,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError, normalize_error


class OpenAIProvider(InferenceProvider):
    def __init__(
        self, api_key: Optional[str], base_url: Optional[str], model_ids: list[str]
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._configured_models = model_ids
        self._client: Any = None
        if api_key:
            from openai import AsyncOpenAI

            kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = AsyncOpenAI(**kwargs)

    @property
    def name(self) -> str:
        return "openai"

    def configured(self) -> bool:
        return bool(self._api_key)

    def capabilities(self) -> list[ModelCapability]:
        return [
            ModelCapability(
                model_id=model_id,
                provider=self.name,
                status="unknown",
                pricing_source=None,
                pricing_effective_date=date.today(),
            )
            for model_id in self._configured_models
        ]

    async def discover(self) -> list[ModelCapability]:
        if not self._client:
            return self.capabilities()
        page = await self._client.models.list()
        discovered = []
        for model in page.data:
            model_id = str(model.id)
            discovered.append(
                ModelCapability(model_id=model_id, provider=self.name, status="healthy")
            )
        return discovered

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult:
        if not self._client:
            raise ProviderError("OpenAI is not configured", "unconfigured")
        started = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=model,
                    messages=[message.model_dump() for message in messages],
                    max_tokens=max_output_tokens,
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice and choice.message else ""
        usage = getattr(response, "usage", None)
        token_usage = TokenUsage(
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            source="provider" if usage else "unavailable",
        )
        output = ChatCompletionResponse(
            id=str(getattr(response, "id", request_id)),
            model=model,
            provider=self.name,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": getattr(choice, "finish_reason", None),
                }
            ],
            usage={
                "prompt_tokens": token_usage.input_tokens or 0,
                "completion_tokens": token_usage.output_tokens or 0,
                "total_tokens": token_usage.total_tokens or 0,
            },
            mock_response=False,
        )
        return InferenceResult(
            response=output,
            usage=token_usage,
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
        if not self._client:
            raise ProviderError("OpenAI is not configured", "unconfigured")
        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=model,
                    messages=[message.model_dump() for message in messages],
                    max_tokens=max_output_tokens,
                    stream=True,
                ),
                timeout=timeout_seconds,
            )
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
