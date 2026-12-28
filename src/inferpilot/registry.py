"""Dynamic provider/model registry with explicit availability states."""

import json
from datetime import date

from inferpilot.models import ModelCapability, ProviderStatus
from inferpilot.providers.base import InferenceProvider


class ModelRegistry:
    def __init__(self, providers: list[InferenceProvider], pricing_json: str = "{}") -> None:
        self.providers = providers
        self._models: list[ModelCapability] = [
            model for provider in providers for model in provider.capabilities()
        ]
        self._pricing = json.loads(pricing_json or "{}")
        self._apply_pricing(self._models)
        self._statuses: list[ProviderStatus] = []

    def _apply_pricing(self, models: list[ModelCapability]) -> None:
        for model in models:
            pricing = self._pricing.get(model.model_id, {})
            for field in (
                "input_cost_per_million",
                "output_cost_per_million",
                "context_window",
                "output_limit",
                "latency_ms",
                "quality_score",
            ):
                if field in pricing:
                    setattr(model, field, pricing[field])
            if pricing.get("source"):
                model.pricing_source = pricing["source"]
            if pricing.get("effective_date"):
                model.pricing_effective_date = date.fromisoformat(pricing["effective_date"])

    async def refresh(self) -> None:
        statuses: list[ProviderStatus] = []
        models: list[ModelCapability] = []
        for provider in self.providers:
            status = await provider.status()
            statuses.append(status)
            discovered = (
                await provider.discover()
                if status.configured and status.status == "healthy"
                else provider.capabilities()
            )
            for model in discovered:
                model.status = status.status if status.status != "healthy" else "healthy"
                models.append(model)
        self._statuses = statuses
        self._apply_pricing(models)
        self._models = models

    def models(self) -> list[ModelCapability]:
        return list(self._models)

    def statuses(self) -> list[ProviderStatus]:
        return list(self._statuses) or [
            ProviderStatus(
                provider=provider.name,
                status="unconfigured" if not provider.configured() else "unknown",
                configured=provider.configured(),
            )
            for provider in self.providers
        ]
