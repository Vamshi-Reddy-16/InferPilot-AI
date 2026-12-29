"""Configurable multi-objective routing with safe deterministic fallbacks."""

from dataclasses import dataclass

from inferpilot.learned import LearnedEstimator
from inferpilot.models import (
    ModelCapability,
    RouteCandidate,
    RouteRequest,
    RouteResponse,
    RoutingTrace,
)
from inferpilot.routing import estimate_request_tokens


@dataclass(frozen=True)
class AdaptiveObjective:
    """Weights for cost, quality, and latency; quality is maximized."""

    cost_weight: float = 0.35
    quality_weight: float = 0.40
    latency_weight: float = 0.25
    uncertainty_weight: float = 0.15
    confidence_threshold: float = 0.55

    def __post_init__(self) -> None:
        if (
            min(
                self.cost_weight,
                self.quality_weight,
                self.latency_weight,
                self.uncertainty_weight,
            )
            < 0
        ):
            raise ValueError("adaptive objective weights must be non-negative")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")


def pareto_frontier(candidates: list[RouteCandidate]) -> list[RouteCandidate]:
    """Return candidates not dominated on known cost, latency, and quality."""
    frontier: list[RouteCandidate] = []
    for candidate in candidates:
        dominated = False
        for other in candidates:
            if other is candidate:
                continue
            other_cost = (
                other.estimated_cost_usd if other.estimated_cost_usd is not None else float("inf")
            )
            cost = (
                candidate.estimated_cost_usd
                if candidate.estimated_cost_usd is not None
                else float("inf")
            )
            other_latency = (
                other.estimated_latency_ms
                if other.estimated_latency_ms is not None
                else float("inf")
            )
            latency = (
                candidate.estimated_latency_ms
                if candidate.estimated_latency_ms is not None
                else float("inf")
            )
            other_quality = (
                other.expected_quality_score if other.expected_quality_score is not None else 0.0
            )
            quality = (
                candidate.expected_quality_score
                if candidate.expected_quality_score is not None
                else 0.0
            )
            no_worse = other_cost <= cost and other_latency <= latency and other_quality >= quality
            strictly_better = (
                other_cost < cost or other_latency < latency or other_quality > quality
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


class AdaptiveRoutingEngine:
    """Apply hard constraints, Pareto filtering, uncertainty, and explainable selection."""

    def __init__(
        self,
        capabilities: list[ModelCapability],
        learned_estimator: LearnedEstimator | None = None,
        objective: AdaptiveObjective = AdaptiveObjective(),
    ) -> None:
        self._capabilities = capabilities
        self._learned_estimator = learned_estimator
        self._objective = objective

    def route(self, request: RouteRequest) -> RouteResponse:
        input_tokens = estimate_request_tokens(request)
        output_tokens = request.constraints.max_output_tokens
        trace = [
            RoutingTrace(
                step="adaptive_objective",
                detail=(
                    f"cost={self._objective.cost_weight}; "
                    f"quality={self._objective.quality_weight}; "
                    f"latency={self._objective.latency_weight}; "
                    f"uncertainty={self._objective.uncertainty_weight}"
                ),
            )
        ]
        candidates: list[RouteCandidate] = []
        for capability in self._capabilities:
            quality = capability.quality_score
            latency = capability.latency_ms
            uncertainty = 0.0
            if self._learned_estimator is not None:
                prediction = self._learned_estimator.predict_with_uncertainty(request, capability)
                if prediction is not None:
                    quality, latency, quality_uncertainty, latency_uncertainty = prediction
                    uncertainty = max(
                        quality_uncertainty, min(1.0, latency_uncertainty / max(latency, 1.0))
                    )
            confidence = max(0.0, min(1.0, 1.0 - uncertainty))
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
            if not capability.supported or capability.status in {"unavailable", "unconfigured"}:
                reasons.append("runtime provider is not healthy")
            if input_tokens + output_tokens > capability.context_window:
                reasons.append("context window is too small")
            if request.constraints.max_latency_ms is not None and (
                latency is None or latency > request.constraints.max_latency_ms
            ):
                reasons.append("latency constraint exceeded or unavailable")
            if request.constraints.max_cost_usd is not None and (
                cost is None or cost > request.constraints.max_cost_usd
            ):
                reasons.append("cost constraint exceeded or unavailable")
            if request.constraints.min_quality_score is not None and (
                quality is None or quality < request.constraints.min_quality_score
            ):
                reasons.append("quality constraint not met or unavailable")
            candidates.append(
                RouteCandidate(
                    model_id=capability.model_id,
                    provider=capability.provider,
                    estimated_cost_usd=cost,
                    expected_quality_score=quality,
                    estimated_latency_ms=latency,
                    prediction_uncertainty=uncertainty,
                    confidence=confidence,
                    eligible=not reasons,
                    rejection_reasons=reasons,
                )
            )
        eligible = [candidate for candidate in candidates if candidate.eligible]
        trace.append(
            RoutingTrace(
                step="health_and_constraints", detail=f"{len(eligible)}/{len(candidates)} eligible"
            )
        )
        if not eligible:
            reason = "No healthy model satisfies the supplied constraints"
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
        frontier = pareto_frontier(eligible)
        trace.append(
            RoutingTrace(step="pareto_frontier", detail=f"{len(frontier)} non-dominated candidates")
        )
        costs = [candidate.estimated_cost_usd or 0.0 for candidate in frontier]
        latencies = [candidate.estimated_latency_ms or 0.0 for candidate in frontier]
        max_cost = max(costs) or 1.0
        max_latency = max(latencies) or 1.0
        ranked = sorted(
            frontier,
            key=lambda candidate: (
                self._objective.cost_weight * (candidate.estimated_cost_usd or max_cost) / max_cost
                + self._objective.quality_weight * (1 - (candidate.expected_quality_score or 0.0))
                + self._objective.latency_weight
                * (candidate.estimated_latency_ms or max_latency)
                / max_latency
                + self._objective.uncertainty_weight * (candidate.prediction_uncertainty or 0.0),
                candidate.model_id,
            ),
        )
        selected = ranked[0]
        escalated = bool(
            selected.confidence is not None
            and selected.confidence < self._objective.confidence_threshold
        )
        if escalated:
            trace.append(
                RoutingTrace(
                    step="confidence_escalation",
                    detail=(
                        f"Selected estimate confidence {selected.confidence:.3f} is below "
                        f"threshold {self._objective.confidence_threshold:.3f}; "
                        "deterministic fallback remains available"
                    ),
                )
            )
        trace.append(
            RoutingTrace(
                step="selection", detail=f"Selected {selected.model_id} from Pareto frontier"
            )
        )
        non_frontier = [candidate for candidate in candidates if candidate not in frontier]
        return RouteResponse(
            selected_model=selected.model_id,
            selected_provider=selected.provider,
            input_tokens=input_tokens,
            estimated_output_tokens=output_tokens,
            estimated_cost_usd=selected.estimated_cost_usd,
            expected_quality_score=selected.expected_quality_score,
            estimated_latency_ms=selected.estimated_latency_ms,
            routing_confidence=selected.confidence,
            escalated=escalated,
            candidates=ranked + non_frontier,
            trace=trace,
        )
