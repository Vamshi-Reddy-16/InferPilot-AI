"""Deterministic, explainable routing baseline."""

from dataclasses import dataclass

from inferpilot.learned import LearnedEstimator
from inferpilot.models import (
    ModelCapability,
    RouteCandidate,
    RouteRequest,
    RouteResponse,
    RoutingTrace,
)


def estimate_input_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def estimate_request_tokens(request: RouteRequest) -> int:
    return sum(estimate_input_tokens(message.content) for message in request.messages)


@dataclass(frozen=True)
class RoutingPolicy:
    name: str
    cost_weight: float
    quality_weight: float
    latency_weight: float


POLICIES = {
    "balanced": RoutingPolicy("balanced", 0.35, 0.40, 0.25),
    "cost": RoutingPolicy("cost", 0.75, 0.15, 0.10),
    "quality": RoutingPolicy("quality", 0.10, 0.75, 0.15),
    "latency": RoutingPolicy("latency", 0.10, 0.20, 0.70),
}


class RoutingEngine:
    def __init__(
        self,
        capabilities: list[ModelCapability],
        learned_estimator: LearnedEstimator | None = None,
    ) -> None:
        self._capabilities = capabilities
        self._learned_estimator = learned_estimator

    def route(self, request: RouteRequest) -> RouteResponse:
        policy_name = request.policy or "balanced"
        policy = POLICIES[policy_name]
        input_tokens = estimate_request_tokens(request)
        output_tokens = request.constraints.max_output_tokens
        trace = [
            RoutingTrace(
                step="complexity",
                detail=f"Estimated input tokens={input_tokens}; output budget={output_tokens}",
            ),
            RoutingTrace(step="policy", detail=f"Applied '{policy.name}' policy"),
        ]
        candidates: list[RouteCandidate] = []
        learned_used = False
        for capability in self._capabilities:
            expected_quality = capability.quality_score
            expected_latency = capability.latency_ms
            if self._learned_estimator is not None:
                prediction = self._learned_estimator.predict(request, capability)
                if prediction is not None:
                    expected_quality, expected_latency = prediction
                    learned_used = True
            cost = None
            if (
                capability.input_cost_per_million is not None
                and capability.output_cost_per_million is not None
            ):
                cost = (
                    input_tokens * capability.input_cost_per_million
                    + output_tokens * capability.output_cost_per_million
                ) / 1_000_000
            reasons: list[str] = []
            if not capability.supported:
                reasons.append("model is unavailable")
            if input_tokens + output_tokens > capability.context_window:
                reasons.append("context window is too small")
            if request.constraints.max_latency_ms is not None and (
                expected_latency is None or expected_latency > request.constraints.max_latency_ms
            ):
                reasons.append(
                    "latency is unavailable"
                    if capability.latency_ms is None
                    else "latency constraint exceeded"
                )
            if request.constraints.max_cost_usd is not None and (
                cost is None or cost > request.constraints.max_cost_usd
            ):
                reasons.append(
                    "pricing is unavailable" if cost is None else "cost constraint exceeded"
                )
            if request.constraints.min_quality_score is not None and (
                expected_quality is None or expected_quality < request.constraints.min_quality_score
            ):
                reasons.append(
                    "quality is unavailable"
                    if capability.quality_score is None
                    else "quality constraint not met"
                )
            candidates.append(
                RouteCandidate(
                    model_id=capability.model_id,
                    provider=capability.provider,
                    estimated_cost_usd=cost,
                    expected_quality_score=expected_quality,
                    estimated_latency_ms=expected_latency,
                    eligible=not reasons,
                    rejection_reasons=reasons,
                )
            )
        eligible = [candidate for candidate in candidates if candidate.eligible]
        if learned_used:
            trace.append(
                RoutingTrace(
                    step="learned_estimates",
                    detail="Used validated learned quality/latency estimates",
                )
            )
        trace.append(
            RoutingTrace(
                step="eligibility",
                detail=f"{len(eligible)}/{len(candidates)} models satisfy constraints",
            )
        )
        if not eligible:
            reason = "No model satisfies the supplied constraints"
            trace.append(RoutingTrace(step="rejection", detail=reason))
            return RouteResponse(
                selected_model=None,
                selected_provider=None,
                input_tokens=input_tokens,
                estimated_output_tokens=output_tokens,
                estimated_cost_usd=None,
                expected_quality_score=None,
                estimated_latency_ms=None,
                candidates=candidates,
                trace=trace,
                rejection_reason=reason,
            )
        known_costs = [
            candidate.estimated_cost_usd
            for candidate in eligible
            if candidate.estimated_cost_usd is not None
        ]
        known_latencies = [
            candidate.estimated_latency_ms
            for candidate in eligible
            if candidate.estimated_latency_ms is not None
        ]
        max_cost = max(known_costs) if known_costs else 1
        max_latency = max(known_latencies) if known_latencies else 1
        preferred_model = getattr(request, "model", None)
        ranked = sorted(
            eligible,
            key=lambda candidate: (
                0 if preferred_model and candidate.model_id == preferred_model else 1,
                policy.cost_weight * (candidate.estimated_cost_usd or max_cost * 2) / max_cost
                + policy.quality_weight * (1 - (candidate.expected_quality_score or 0))
                + policy.latency_weight
                * (candidate.estimated_latency_ms or max_latency * 2)
                / max_latency,
                candidate.model_id,
            ),
        )
        selected = ranked[0]
        trace.append(
            RoutingTrace(
                step="selection",
                detail=f"Selected {selected.model_id}; ranked fallback count={len(ranked)}",
            )
        )
        return RouteResponse(
            selected_model=selected.model_id,
            selected_provider=selected.provider,
            input_tokens=input_tokens,
            estimated_output_tokens=output_tokens,
            estimated_cost_usd=selected.estimated_cost_usd,
            expected_quality_score=selected.expected_quality_score,
            estimated_latency_ms=selected.estimated_latency_ms,
            candidates=ranked,
            trace=trace,
        )
