"""Routing plus bounded fallback execution."""

import asyncio
import random
import time
import uuid
from collections.abc import AsyncIterator

from inferpilot.adaptive import AdaptiveObjective, AdaptiveRoutingEngine
from inferpilot.cache import CacheManager
from inferpilot.config import Settings
from inferpilot.context import ContextOptimization, optimize_context
from inferpilot.metrics import Metrics
from inferpilot.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    InferenceResult,
    RouteResponse,
    RoutingTrace,
    TokenUsage,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError
from inferpilot.registry import ModelRegistry
from inferpilot.reliability import ProviderCircuitRegistry
from inferpilot.routing import RoutingEngine
from inferpilot.telemetry import PostgresTelemetryStore, TelemetryStore


class InferenceGateway:
    def __init__(
        self,
        providers: list[InferenceProvider],
        registry: ModelRegistry,
        telemetry: TelemetryStore | PostgresTelemetryStore,
        settings: Settings,
        cache: CacheManager | None = None,
        circuits: ProviderCircuitRegistry | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.providers = {provider.name: provider for provider in providers}
        self.registry = registry
        self.telemetry = telemetry
        self.settings = settings
        self.cache = cache
        self.circuits = circuits or ProviderCircuitRegistry(
            settings.circuit_failure_threshold, settings.circuit_recovery_seconds
        )
        self._concurrency = asyncio.Semaphore(settings.max_concurrent_requests)
        self.metrics = metrics or Metrics()

    def route(self, request: ChatCompletionRequest) -> RouteResponse:
        if self.settings.routing_mode == "adaptive":
            estimator = None
            if self.settings.enable_learned_routing:
                from inferpilot.learned import LearnedEstimator

                estimator = LearnedEstimator.load(self.settings.learned_artifact_path)
            return AdaptiveRoutingEngine(
                self.registry.models(),
                estimator,
                AdaptiveObjective(
                    self.settings.adaptive_cost_weight,
                    self.settings.adaptive_quality_weight,
                    self.settings.adaptive_latency_weight,
                    self.settings.adaptive_uncertainty_weight,
                    self.settings.adaptive_confidence_threshold,
                ),
            ).route(request)
        return RoutingEngine(self.registry.models()).route(request)

    async def complete(
        self, request: ChatCompletionRequest
    ) -> tuple[str, InferenceResult, RouteResponse]:
        async with self._concurrency:
            return await self._complete(request)

    async def _complete(
        self, request: ChatCompletionRequest
    ) -> tuple[str, InferenceResult, RouteResponse]:
        request_id = str(uuid.uuid4())
        context = (
            optimize_context(
                request.messages,
                self.settings.max_request_tokens,
                compress=self.settings.context_compression,
            )
            if self.settings.enable_context_optimization
            else ContextOptimization(
                request.messages,
                sum(max(1, (len(message.content) + 3) // 4) for message in request.messages),
                sum(max(1, (len(message.content) + 3) // 4) for message in request.messages),
                0,
                0,
                False,
            )
        )
        effective_request = request.model_copy(update={"messages": context.messages})
        estimated_request_tokens = sum(
            max(1, (len(message.content) + 3) // 4) for message in effective_request.messages
        )
        if estimated_request_tokens > self.settings.max_request_tokens:
            raise ProviderError("request exceeds configured size limit", "request_too_large")
        route = self.route(effective_request)
        if not route.candidates or not route.selected_model:
            await self.telemetry.record_request(
                {
                    "request_id": request_id,
                    "tenant_id": effective_request.cache_scope,
                    "success": False,
                    "error_classification": "no_eligible_model",
                }
            )
            raise ProviderError("No model satisfies the supplied constraints", "no_eligible_model")
        prompt = "\n".join(message.content for message in effective_request.messages)
        generation = {
            "max_output_tokens": effective_request.constraints.max_output_tokens,
            "policy": effective_request.policy,
        }
        cache_key = CacheManager.fingerprint(
            prompt,
            route.selected_model,
            route.selected_provider or "",
            generation,
            effective_request.cache_scope,
        )
        if self.cache and self.settings.enable_exact_cache:
            cached = self.cache.get_exact(cache_key)
            semantic_hit = False
            if cached is None and self.settings.enable_semantic_cache:
                cached = self.cache.get_semantic(
                    prompt,
                    route.selected_model,
                    route.selected_provider or "",
                    generation,
                    effective_request.cache_scope,
                    None,
                )
                semantic_hit = cached is not None
            if cached is not None:
                self.metrics.inc("inferpilot_cache_hits_total")
                cached_response = ChatCompletionResponse.model_validate(cached.response)
                cached_route = RouteResponse.model_validate(cached.route)
                cached_response = cached_response.model_copy(
                    update={
                        "metadata": {
                            **cached_response.metadata,
                            "cache": {"hit": True, "semantic": semantic_hit},
                            "context_optimization": context.metadata(),
                        }
                    }
                )
                cached_result = InferenceResult(
                    response=cached_response,
                    usage=TokenUsage(
                        input_tokens=cached_response.usage.get("prompt_tokens"),
                        output_tokens=cached_response.usage.get("completion_tokens"),
                        total_tokens=cached_response.usage.get("total_tokens"),
                        source="provider",
                    ),
                    total_latency_ms=0,
                    estimated_cost_usd=0,
                )
                cached_route.trace.append(RoutingTrace(step="cache", detail="response cache hit"))
                await self.telemetry.record_request(
                    {
                        "request_id": request_id,
                        "tenant_id": effective_request.cache_scope,
                        "selected_model": route.selected_model,
                        "selected_provider": route.selected_provider,
                        "success": True,
                        "total_latency_ms": 0,
                        "estimated_cost_usd": 0,
                        "input_tokens": cached_response.usage.get("prompt_tokens"),
                        "output_tokens": cached_response.usage.get("completion_tokens"),
                        "total_tokens": cached_response.usage.get("total_tokens"),
                    }
                )
                return request_id, cached_result, cached_route
        started = time.perf_counter()
        deadline = started + self.settings.request_timeout_seconds
        budget = self.settings.default_budget_usd
        spent = 0.0
        errors: list[str] = []
        for index, candidate in enumerate(route.candidates):
            if not candidate.eligible:
                continue
            provider = self.providers.get(candidate.provider)
            if provider is None:
                continue
            if not await self.circuits.allow(candidate.provider):
                errors.append(f"circuit open: {candidate.provider}")
                continue
            if budget is not None and (
                candidate.estimated_cost_usd is None
                or spent + candidate.estimated_cost_usd > budget
            ):
                errors.append("spending budget exceeded")
                continue
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                errors.append("request deadline exceeded")
                break
            attempt_started = time.perf_counter()
            for retry in range(self.settings.max_retries + 1):
                try:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        errors.append("request deadline exceeded")
                        break
                    result = await provider.complete(
                        candidate.model_id,
                        effective_request.messages,
                        effective_request.constraints.max_output_tokens,
                        remaining,
                        request_id,
                    )
                    await self.circuits.success(candidate.provider)
                    self.metrics.inc(
                        "inferpilot_provider_success_total", labels={"provider": candidate.provider}
                    )
                    capability = next(
                        (
                            item
                            for item in self.registry.models()
                            if item.model_id == candidate.model_id
                        ),
                        None,
                    )
                    if (
                        capability
                        and result.usage.input_tokens is not None
                        and result.usage.output_tokens is not None
                        and capability.input_cost_per_million is not None
                        and capability.output_cost_per_million is not None
                    ):
                        result.estimated_cost_usd = (
                            result.usage.input_tokens * capability.input_cost_per_million
                            + result.usage.output_tokens * capability.output_cost_per_million
                        ) / 1_000_000
                    if budget is not None and (
                        result.estimated_cost_usd is None
                        or spent + result.estimated_cost_usd > budget
                    ):
                        errors.append("spending budget exceeded")
                        break
                    if result.estimated_cost_usd is not None:
                        spent += result.estimated_cost_usd
                    result.response = result.response.model_copy(
                        update={
                            "metadata": {
                                **result.response.metadata,
                                "cache": {"hit": False},
                                "context_optimization": context.metadata(),
                            }
                        }
                    )
                    if self.cache and self.settings.enable_exact_cache:
                        self.cache.put(
                            cache_key,
                            result.response.model_dump(mode="json", by_alias=True),
                            route.model_dump(mode="json"),
                            candidate.model_id,
                            candidate.provider,
                            generation,
                            effective_request.cache_scope,
                            prompt,
                        )
                    await self.telemetry.record_attempt(
                        {
                            "request_id": request_id,
                            "tenant_id": effective_request.cache_scope,
                            "provider": candidate.provider,
                            "model": candidate.model_id,
                            "attempt_number": index + retry + 1,
                            "success": True,
                            "input_tokens": result.usage.input_tokens,
                            "output_tokens": result.usage.output_tokens,
                            "estimated_input_tokens": route.input_tokens,
                            "estimated_output_tokens": route.estimated_output_tokens,
                            "time_to_first_token_ms": result.time_to_first_token_ms,
                            "total_latency_ms": result.total_latency_ms,
                            "estimated_cost_usd": result.estimated_cost_usd,
                            "fallback_reason": errors[-1] if errors else None,
                        }
                    )
                    await self.telemetry.record_request(
                        {
                            "request_id": request_id,
                            "tenant_id": effective_request.cache_scope,
                            "selected_model": candidate.model_id,
                            "selected_provider": candidate.provider,
                            "success": True,
                            "total_latency_ms": (time.perf_counter() - started) * 1000,
                            "estimated_cost_usd": result.estimated_cost_usd,
                            "input_tokens": result.usage.input_tokens,
                            "output_tokens": result.usage.output_tokens,
                            "total_tokens": result.usage.total_tokens,
                        }
                    )
                    self.metrics.observe(
                        "inferpilot_request_latency_ms", (time.perf_counter() - started) * 1000
                    )
                    return request_id, result, route
                except ProviderError as exc:
                    await self.circuits.failure(candidate.provider)
                    self.metrics.inc(
                        "inferpilot_provider_errors_total",
                        labels={"provider": candidate.provider, "error": exc.classification},
                    )
                    errors.append(exc.classification)
                    await self.telemetry.record_attempt(
                        {
                            "request_id": request_id,
                            "tenant_id": effective_request.cache_scope,
                            "provider": candidate.provider,
                            "model": candidate.model_id,
                            "attempt_number": index + retry + 1,
                            "success": False,
                            "estimated_input_tokens": route.input_tokens,
                            "estimated_output_tokens": route.estimated_output_tokens,
                            "total_latency_ms": (time.perf_counter() - attempt_started) * 1000,
                            "error_classification": exc.classification,
                            "fallback_reason": "retry"
                            if exc.transient and retry < self.settings.max_retries
                            else "fallback",
                        }
                    )
                    if not exc.transient or retry >= self.settings.max_retries:
                        break
                    delay = min(
                        self.settings.retry_base_delay_seconds * (2**retry),
                        max(0, deadline - time.perf_counter()),
                    )
                    await asyncio.sleep(random.uniform(0, delay))
            if time.perf_counter() >= deadline:
                break
        await self.telemetry.record_request(
            {
                "request_id": request_id,
                "tenant_id": effective_request.cache_scope,
                "success": False,
                "total_latency_ms": (time.perf_counter() - started) * 1000,
                "error_classification": errors[-1] if errors else "provider_unavailable",
            }
        )
        raise ProviderError(
            "All eligible providers failed: " + ", ".join(errors), "fallback_exhausted"
        )

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[tuple[str, bool]]:
        async with self._concurrency:
            async for item in self._stream(request):
                yield item

    async def _stream(self, request: ChatCompletionRequest) -> AsyncIterator[tuple[str, bool]]:
        """Yield provider chunks; fallback is forbidden after the first chunk."""
        request_id = str(uuid.uuid4())
        route = self.route(request)
        if not route.selected_model or not route.selected_provider:
            raise ProviderError("No model satisfies the supplied constraints", "no_eligible_model")
        provider = self.providers.get(route.selected_provider)
        if provider is None:
            raise ProviderError("Selected provider is unavailable", "provider_unavailable")
        started = time.perf_counter()
        first = True
        try:
            async for chunk in provider.stream(
                route.selected_model,
                request.messages,
                request.constraints.max_output_tokens,
                self.settings.request_timeout_seconds,
                request_id,
            ):
                yield chunk, first
                first = False
        except asyncio.CancelledError:
            await self.telemetry.record_request(
                {
                    "request_id": request_id,
                    "tenant_id": request.cache_scope,
                    "selected_model": route.selected_model,
                    "selected_provider": route.selected_provider,
                    "success": False,
                    "total_latency_ms": (time.perf_counter() - started) * 1000,
                    "error_classification": "client_cancelled",
                }
            )
            raise
        except ProviderError as exc:
            await self.telemetry.record_request(
                {
                    "request_id": request_id,
                    "tenant_id": request.cache_scope,
                    "selected_model": route.selected_model,
                    "selected_provider": route.selected_provider,
                    "success": False,
                    "total_latency_ms": (time.perf_counter() - started) * 1000,
                    "error_classification": exc.classification,
                }
            )
            raise
        await self.telemetry.record_request(
            {
                "request_id": request_id,
                "tenant_id": request.cache_scope,
                "selected_model": route.selected_model,
                "selected_provider": route.selected_provider,
                "success": True,
                "total_latency_ms": (time.perf_counter() - started) * 1000,
            }
        )
