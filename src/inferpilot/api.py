"""FastAPI application and HTTP error handling."""

from typing import Optional

from fastapi import FastAPI, HTTPException

from inferpilot import __version__
from inferpilot.config import get_settings
from inferpilot.logging import configure_logging
from inferpilot.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCapability,
    RouteRequest,
    RouteResponse,
)
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.mock import default_providers
from inferpilot.routing import RoutingEngine


def create_app(providers: Optional[list[InferenceProvider]] = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    active_providers = providers or default_providers()
    capabilities = [
        capability for provider in active_providers for capability in provider.capabilities()
    ]
    provider_by_name = {provider.name: provider for provider in active_providers}
    engine = RoutingEngine(capabilities)
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Deterministic LLM inference routing gateway.",
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/models", response_model=list[ModelCapability], tags=["models"])
    def models() -> list[ModelCapability]:
        return capabilities

    @app.post("/v1/route", response_model=RouteResponse, tags=["routing"])
    def route(request: RouteRequest) -> RouteResponse:
        return engine.route(request)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["chat"])
    def chat(request: ChatCompletionRequest) -> ChatCompletionResponse:
        routed = engine.route(request)
        if not routed.selected_model or not routed.selected_provider:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "no_eligible_model",
                    "message": routed.rejection_reason,
                    "trace": routed.trace,
                },
            )
        provider = provider_by_name[routed.selected_provider]
        return provider.complete(
            routed.selected_model, request.messages, request.constraints.max_output_tokens
        )

    return app


app = create_app()
