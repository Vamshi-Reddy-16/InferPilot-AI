"""Async Ollama HTTP API adapter."""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inferpilot.models import (
    ChatCompletionResponse,
    ChatMessage,
    InferenceResult,
    ModelCapability,
    TokenUsage,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError, normalize_error


class OllamaProvider(InferenceProvider):
    def __init__(self, base_url: str, model_ids: list[str]) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_ids = model_ids

    @property
    def name(self) -> str:
        return "ollama"

    def configured(self) -> bool:
        return bool(self._model_ids)

    def capabilities(self) -> list[ModelCapability]:
        return [
            ModelCapability(model_id=model_id, provider=self.name, status="unknown")
            for model_id in self._model_ids
        ]

    async def discover(self) -> list[ModelCapability]:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self._base_url}/api/tags")
                response.raise_for_status()
                models = response.json().get("models", [])
            return [
                ModelCapability(model_id=str(item["name"]), provider=self.name, status="healthy")
                for item in models
            ]
        except Exception as exc:
            raise normalize_error(exc) from exc

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> InferenceResult:
        started = time.perf_counter()
        payload = {
            "model": model,
            "messages": [message.model_dump() for message in messages],
            "stream": False,
            "options": {"num_predict": max_output_tokens},
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(f"{self._base_url}/api/chat", json=payload)
                response.raise_for_status()
                data: dict[str, Any] = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
        prompt_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")
        usage = TokenUsage(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=(prompt_tokens + output_tokens)
            if prompt_tokens is not None and output_tokens is not None
            else None,
            source="provider" if prompt_tokens is not None else "unavailable",
        )
        content = (data.get("message") or {}).get("content", "")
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
                "prompt_tokens": prompt_tokens or 0,
                "completion_tokens": output_tokens or 0,
                "total_tokens": usage.total_tokens or 0,
            },
            mock_response=False,
        )
        return InferenceResult(
            response=output, usage=usage, total_latency_ms=(time.perf_counter() - started) * 1000
        )

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout_seconds: float,
        request_id: str,
    ) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "messages": [message.model_dump() for message in messages],
            "stream": True,
            "options": {"num_predict": max_output_tokens},
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                async with client.stream(
                    "POST", f"{self._base_url}/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            content = (json.loads(line).get("message") or {}).get("content", "")
                            if content:
                                yield content
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError("provider request timed out", "timeout", True) from exc
        except Exception as exc:
            raise normalize_error(exc) from exc
