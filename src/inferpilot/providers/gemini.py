"""Async Google Gen AI SDK provider adapter."""

import asyncio
import time
from collections.abc import AsyncIterator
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


class GeminiProvider(InferenceProvider):
    def __init__(self, api_key: Optional[str], model_ids: list[str]) -> None:
        self._api_key = api_key
        self._model_ids = model_ids
        self._client: Any = None
        if api_key:
            from google import genai

            self._client = genai.Client(api_key=api_key)

    @property
    def name(self) -> str:
        return "gemini"

    def configured(self) -> bool:
        return bool(self._api_key)

    def capabilities(self) -> list[ModelCapability]:
        return [
            ModelCapability(model_id=model_id, provider=self.name, status="unknown")
            for model_id in self._model_ids
        ]

    async def discover(self) -> list[ModelCapability]:
        if not self._client:
            return self.capabilities()
        models = await asyncio.to_thread(lambda: list(self._client.models.list()))
        return [
            ModelCapability(
                model_id=str(model.name).removeprefix("models/"),
                provider=self.name,
                status="healthy",
            )
            for model in models
            if "generateContent" in (getattr(model, "supported_actions", []) or [])
        ]

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult:
        if not self._client:
            raise ProviderError("Gemini is not configured", "unconfigured")
        from google.genai import types

        prompt = "\n".join(f"{message.role}: {message.content}" for message in messages)
        started = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
        usage = getattr(response, "usage_metadata", None)
        token_usage = TokenUsage(
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
            source="provider" if usage else "unavailable",
        )
        content = getattr(response, "text", "") or ""
        output = ChatCompletionResponse(
            id=request_id,
            model=model,
            provider=self.name,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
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
            raise ProviderError("Gemini is not configured", "unconfigured")
        from google.genai import types

        prompt = "\n".join(f"{message.role}: {message.content}" for message in messages)
        try:
            stream = await asyncio.wait_for(
                self._client.aio.models.generate_content_stream(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
                ),
                timeout=timeout_seconds,
            )
            async for chunk in stream:
                text = getattr(chunk, "text", "") or ""
                if text:
                    yield text
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
