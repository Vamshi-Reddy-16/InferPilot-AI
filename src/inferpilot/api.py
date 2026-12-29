"""FastAPI application and HTTP error handling."""

import json
from collections.abc import AsyncIterator
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from inferpilot import __version__
from inferpilot.adaptive import AdaptiveObjective, AdaptiveRoutingEngine
from inferpilot.cache import CacheManager, RedisCacheBackend, SentenceTransformerEmbedder
from inferpilot.config import Settings, get_settings
from inferpilot.gateway import InferenceGateway
from inferpilot.learned import LearnedEstimator
from inferpilot.logging import configure_logging
from inferpilot.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapability,
    ProviderStatus,
    RouteRequest,
    RouteResponse,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError
from inferpilot.providers.gemini import GeminiProvider
from inferpilot.providers.mock import default_providers
from inferpilot.providers.ollama import OllamaProvider
from inferpilot.providers.openai import OpenAIProvider
from inferpilot.registry import ModelRegistry
from inferpilot.routing import RoutingEngine
from inferpilot.telemetry import TelemetryStore


def _model_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def configured_providers(settings: Settings) -> list[InferenceProvider]:
    return [
        *default_providers(),
        OpenAIProvider(
            settings.openai_api_key, settings.openai_base_url, _model_list(settings.openai_models)
        ),
        GeminiProvider(settings.gemini_api_key, _model_list(settings.gemini_models)),
        OllamaProvider(settings.ollama_base_url, _model_list(settings.ollama_models)),
    ]


def create_app(providers: Optional[list[InferenceProvider]] = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    active_providers = providers or configured_providers(settings)
    registry = ModelRegistry(active_providers, settings.pricing_json)
    telemetry = TelemetryStore(settings.telemetry_db_path)
    embedder = None
    if settings.enable_semantic_cache:
        try:
            embedder = SentenceTransformerEmbedder(settings.semantic_cache_model)
        except RuntimeError:
            embedder = None
    backend = (
        RedisCacheBackend.from_url(settings.cache_redis_url)
        if settings.cache_backend == "redis" and settings.cache_redis_url
        else None
    )
    cache = CacheManager(
        ttl_seconds=settings.cache_ttl_seconds,
        capacity=settings.cache_capacity,
        semantic_enabled=settings.enable_semantic_cache and embedder is not None,
        similarity_threshold=settings.semantic_cache_threshold,
        semantic_quality_floor=settings.semantic_cache_quality_floor,
        embedder=embedder,
        backend=backend,
    )
    gateway = InferenceGateway(active_providers, registry, telemetry, settings, cache)
    learned_estimator = (
        LearnedEstimator.load(settings.learned_artifact_path)
        if settings.enable_learned_routing
        else None
    )
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Multi-provider LLM inference gateway. Live provider integrations are opt-in.",
    )

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/providers", response_model=list[ProviderStatus], tags=["providers"])
    async def provider_statuses() -> list[ProviderStatus]:
        await registry.refresh()
        return registry.statuses()

    @app.get("/v1/models", response_model=list[ModelCapability], tags=["models"])
    async def models() -> list[ModelCapability]:
        return registry.models()

    @app.post("/v1/route", response_model=RouteResponse, tags=["routing"])
    async def route(request: RouteRequest) -> RouteResponse:
        if settings.routing_mode == "adaptive":
            return AdaptiveRoutingEngine(
                registry.models(),
                learned_estimator,
                AdaptiveObjective(
                    settings.adaptive_cost_weight,
                    settings.adaptive_quality_weight,
                    settings.adaptive_latency_weight,
                    settings.adaptive_uncertainty_weight,
                    settings.adaptive_confidence_threshold,
                ),
            ).route(request)
        return RoutingEngine(registry.models(), learned_estimator).route(request)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["chat"])
    async def chat(request: ChatCompletionRequest) -> ChatCompletionResponse:
        if request.stream:

            async def events() -> AsyncIterator[str]:
                try:
                    async for chunk, _ in gateway.stream(request):
                        payload_event: dict[str, object] = {
                            "choices": [{"delta": {"content": chunk}}]
                        }
                        yield f"data: {json.dumps(payload_event)}\n\n"
                    yield "data: [DONE]\n\n"
                except ProviderError as exc:
                    payload_error: dict[str, object] = {
                        "error": {"code": exc.classification, "message": str(exc)}
                    }
                    yield f"data: {json.dumps(payload_error)}\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")  # type: ignore[return-value]
        try:
            _, result, _ = await gateway.complete(request)
            return result.response
        except ProviderError as exc:
            raise HTTPException(
                status_code=422
                if exc.classification in {"no_eligible_model", "spending_budget_exceeded"}
                else 503,
                detail={"code": exc.classification, "message": str(exc)},
            ) from exc

    @app.get("/v1/metrics/summary", tags=["telemetry"])
    async def metrics_summary() -> dict[str, object]:
        return await telemetry.summary()

    @app.get("/v1/cache/stats", tags=["cache"])
    async def cache_stats() -> dict[str, int | float]:
        return cache.snapshot()

    @app.delete("/v1/cache", tags=["cache"])
    async def invalidate_cache(
        x_cache_admin_token: str | None = Header(default=None),
    ) -> dict[str, int | float]:
        if not settings.cache_admin_token or x_cache_admin_token != settings.cache_admin_token:
            raise HTTPException(status_code=403, detail="cache invalidation is not authorized")
        cache.invalidate()
        return cache.snapshot()

    @app.get("/v1/requests/{request_id}", tags=["telemetry"])
    async def request_trace(request_id: str) -> dict[str, object]:
        trace = await telemetry.get_request(request_id)
        if trace is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "request_not_found", "message": "Request ID not found"},
            )
        return trace

    return app


app = create_app()
