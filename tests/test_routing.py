from inferpilot.models import ChatMessage, RouteConstraints, RouteRequest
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
