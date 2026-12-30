"""FastAPI application and HTTP error handling."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from inferpilot import __version__
from inferpilot.adaptive import AdaptiveObjective, AdaptiveRoutingEngine
from inferpilot.cache import CacheManager, RedisCacheBackend, SentenceTransformerEmbedder
from inferpilot.config import Settings, get_settings
from inferpilot.gateway import InferenceGateway
from inferpilot.learned import LearnedEstimator
from inferpilot.logging import configure_logging
from inferpilot.metrics import Metrics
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
from inferpilot.security import ApiKeyStore, Principal, RateLimiter, RedisRateLimiter
from inferpilot.telemetry import PostgresTelemetryStore, TelemetryStore
from inferpilot.tracing import request_span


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
    telemetry = (
        PostgresTelemetryStore(settings.telemetry_postgres_dsn)
        if settings.telemetry_backend == "postgres" and settings.telemetry_postgres_dsn
        else TelemetryStore(settings.telemetry_db_path)
    )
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
    keys = ApiKeyStore(settings.api_key_store_path)
    limiter = (
        RedisRateLimiter.from_url(settings.rate_limit_redis_url, settings.requests_per_minute)
        if settings.rate_limit_redis_url
        else RateLimiter(settings.requests_per_minute)
    )
    metrics = Metrics()
    gateway.metrics = metrics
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
    allowed_origins = [
        origin.strip() for origin in settings.cors_allowed_origins.split(",") if origin.strip()
    ]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key", "X-Cache-Admin-Token", "X-Request-ID"],
        )

    def principal_for(api_key: str | None) -> Principal:
        principal = keys.verify(api_key)
        if principal is None:
            if settings.api_auth_required:
                raise HTTPException(status_code=401, detail="invalid API credentials")
            return Principal("public", "developer", "anonymous")
        return principal

    def enforce_rate_limit(principal: Principal) -> None:
        if not limiter.allow(principal.tenant_id):
            raise HTTPException(status_code=429, detail="tenant rate limit exceeded")

    def require_admin(api_key: str | None, admin_token: str | None) -> Principal:
        if settings.api_admin_bootstrap_token and admin_token == settings.api_admin_bootstrap_token:
            return Principal("system", "admin", "bootstrap")
        principal = principal_for(api_key)
        if principal.role != "admin":
            raise HTTPException(status_code=403, detail="admin role required")
        return principal

    @app.middleware("http")
    async def correlation_id(request: Request, call_next: object) -> object:
        request_id = request.headers.get("X-Request-ID") or __import__("uuid").uuid4().hex
        with request_span(request.url.path) as span:
            if span is not None and hasattr(span, "set_attribute"):
                span.set_attribute("http.request_id", request_id)
            response = await call_next(request)  # type: ignore[operator]
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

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
    async def route(
        request: RouteRequest, x_api_key: str | None = Header(default=None)
    ) -> RouteResponse:
        principal = principal_for(x_api_key)
        enforce_rate_limit(principal)
        request = request.model_copy(update={"cache_scope": principal.tenant_id})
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
    async def chat(
        request: ChatCompletionRequest, x_api_key: str | None = Header(default=None)
    ) -> ChatCompletionResponse:
        principal = principal_for(x_api_key)
        enforce_rate_limit(principal)
        request = request.model_copy(update={"cache_scope": principal.tenant_id})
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
    async def metrics_summary(x_api_key: str | None = Header(default=None)) -> dict[str, object]:
        principal = principal_for(x_api_key)
        return await telemetry.summary(
            principal.tenant_id if principal.key_id != "anonymous" else None
        )

    @app.get("/v1/metrics/timeseries", tags=["telemetry"])
    async def metrics_timeseries(
        hours: int = 24,
        bucket_minutes: int = 60,
        x_api_key: str | None = Header(default=None),
    ) -> list[dict[str, object]]:
        principal = principal_for(x_api_key)
        return await telemetry.timeseries(
            hours,
            bucket_minutes,
            principal.tenant_id if principal.key_id != "anonymous" else None,
        )

    @app.get("/v1/benchmarks/reports", tags=["benchmarks"])
    async def benchmark_reports() -> list[dict[str, object]]:
        root = Path("data/results")
        reports: list[dict[str, object]] = []
        for report_path in sorted(root.glob("**/report.json")):
            try:
                payload = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            reports.append(
                {
                    "report_id": str(report_path.parent.relative_to(root)),
                    "summary": payload,
                }
            )
        return reports

    @app.get("/v1/ml/status", tags=["ml"])
    async def ml_status() -> dict[str, object]:
        artifact = Path(settings.learned_artifact_path)
        metrics_path = artifact.with_name("metrics.json")
        metrics_payload: object = None
        if metrics_path.is_file():
            try:
                metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                metrics_payload = {"status": "invalid_metrics"}
        return {
            "trained": artifact.is_file(),
            "artifact_path": str(artifact),
            "metrics": metrics_payload,
            "status": "available"
            if artifact.is_file()
            else "blocked_insufficient_or_unavailable_data",
        }

    @app.get("/v1/cache/stats", tags=["cache"])
    async def cache_stats() -> dict[str, int | float]:
        return cache.snapshot()

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.delete("/v1/cache", tags=["cache"])
    async def invalidate_cache(
        x_cache_admin_token: str | None = Header(default=None),
    ) -> dict[str, int | float]:
        if not settings.cache_admin_token or x_cache_admin_token != settings.cache_admin_token:
            raise HTTPException(status_code=403, detail="cache invalidation is not authorized")
        cache.invalidate()
        return cache.snapshot()

    @app.get("/v1/requests/{request_id}", tags=["telemetry"])
    async def request_trace(
        request_id: str, x_api_key: str | None = Header(default=None)
    ) -> dict[str, object]:
        principal = principal_for(x_api_key)
        trace = await telemetry.get_request(
            request_id, principal.tenant_id if principal.key_id != "anonymous" else None
        )
        if trace is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "request_not_found", "message": "Request ID not found"},
            )
        return trace

    @app.get("/v1/requests", tags=["telemetry"])
    async def recent_requests(
        limit: int = 50,
        offset: int = 0,
        x_api_key: str | None = Header(default=None),
    ) -> list[dict[str, object]]:
        principal = principal_for(x_api_key)
        return await telemetry.recent_requests(
            limit,
            offset,
            principal.tenant_id if principal.key_id != "anonymous" else None,
        )

    @app.post("/v1/admin/keys", tags=["admin"])
    async def create_api_key(
        body: object = Body(...),
        x_api_key: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, object]:
        from inferpilot.models import ApiKeyCreateRequest

        require_admin(x_api_key, x_admin_token)
        request_body = ApiKeyCreateRequest.model_validate(body)
        secret, principal = keys.create_key(request_body.tenant_id, request_body.role)
        return {
            "api_key": secret,
            "key_id": principal.key_id,
            "tenant_id": principal.tenant_id,
            "role": principal.role,
        }

    @app.delete("/v1/admin/keys/{key_id}", tags=["admin"])
    async def revoke_api_key(
        key_id: str,
        x_api_key: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, bool]:
        require_admin(x_api_key, x_admin_token)
        return {"revoked": keys.revoke(key_id)}

    @app.get("/v1/admin/keys/audit", tags=["admin"])
    async def audit_api_keys(
        x_api_key: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ) -> list[dict[str, object]]:
        require_admin(x_api_key, x_admin_token)
        return keys.audit()

    return app


app = create_app()
