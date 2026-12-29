from inferpilot.adaptive import AdaptiveRoutingEngine, pareto_frontier
from inferpilot.models import (
    ChatMessage,
    ModelCapability,
    RouteCandidate,
    RouteConstraints,
    RouteRequest,
)
from inferpilot.providers.mock import default_providers
from inferpilot.routing import RoutingEngine, estimate_input_tokens


def test_token_estimation_is_deterministic() -> None:
    assert estimate_input_tokens("abcd") == 1
    assert estimate_input_tokens("") == 1


def test_balanced_route_returns_ranked_fallbacks() -> None:
    result = RoutingEngine(
        [cap for provider in default_providers() for cap in provider.capabilities()]
    ).route(RouteRequest(messages=[ChatMessage(role="user", content="hello")]))
    assert result.selected_model == "mock-small"
    assert [candidate.model_id for candidate in result.candidates] == ["mock-small", "mock-large"]
    assert result.trace[-1].step == "selection"


def test_no_model_satisfies_constraints() -> None:
    result = RoutingEngine(
        [cap for provider in default_providers() for cap in provider.capabilities()]
    ).route(
        RouteRequest(
            messages=[ChatMessage(role="user", content="hello")],
            constraints=RouteConstraints(max_latency_ms=1),
        )
    )
    assert result.selected_model is None
    assert result.rejection_reason == "No model satisfies the supplied constraints"


def test_pareto_frontier_and_adaptive_health_filter() -> None:
    candidates = [
        RouteCandidate(
            model_id="cheap",
            provider="p",
            estimated_cost_usd=0.1,
            expected_quality_score=0.6,
            estimated_latency_ms=300,
            eligible=True,
        ),
        RouteCandidate(
            model_id="dominated",
            provider="p",
            estimated_cost_usd=0.2,
            expected_quality_score=0.5,
            estimated_latency_ms=400,
            eligible=True,
        ),
        RouteCandidate(
            model_id="quality",
            provider="p",
            estimated_cost_usd=0.3,
            expected_quality_score=0.9,
            estimated_latency_ms=500,
            eligible=True,
        ),
    ]
    assert [item.model_id for item in pareto_frontier(candidates)] == ["cheap", "quality"]
    result = AdaptiveRoutingEngine(
        [
            ModelCapability(
                model_id="healthy",
                provider="p",
                status="healthy",
                quality_score=0.8,
                latency_ms=100,
            ),
            ModelCapability(
                model_id="down", provider="p", status="unavailable", quality_score=1.0, latency_ms=1
            ),
        ]
    ).route(RouteRequest(messages=[ChatMessage(role="user", content="hello")]))
    assert result.selected_model == "healthy"
    assert any(
        candidate.model_id == "down" and not candidate.eligible for candidate in result.candidates
    )
    assert any(trace.step == "pareto_frontier" for trace in result.trace)
