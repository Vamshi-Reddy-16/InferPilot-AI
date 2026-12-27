"""Reproducible synthetic-fixture evaluation; results are not production benchmarks."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Optional

from inferpilot.models import ChatMessage, ModelCapability, RouteConstraints, RouteRequest
from inferpilot.routing import RoutingEngine


@dataclass(frozen=True)
class EvaluationRow:
    strategy: str
    fixture: str
    selected_model: Optional[str]
    cost_usd: Optional[float]
    quality_score: Optional[float]
    latency_ms: Optional[float]
    constraint_violations: int
    rejected: bool
    routing_latency_ms: float


def synthetic_fixtures() -> list[tuple[str, RouteRequest]]:
    return [
        (
            "short",
            RouteRequest(
                messages=[ChatMessage(role="user", content="Summarize this note.")],
                constraints=RouteConstraints(max_output_tokens=128),
            ),
        ),
        (
            "reasoning",
            RouteRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Compare two approaches and explain the trade-offs with a "
                            "rigorous step-by-step argument."
                        ),
                    )
                ],
                constraints=RouteConstraints(max_output_tokens=512),
            ),
        ),
        (
            "rejected",
            RouteRequest(
                messages=[ChatMessage(role="user", content="x" * 100)],
                constraints=RouteConstraints(max_output_tokens=512, max_latency_ms=1),
            ),
        ),
    ]


def evaluate(capabilities: Optional[list[ModelCapability]] = None) -> list[EvaluationRow]:
    specs = capabilities or [
        ModelCapability(
            model_id="mock-small",
            provider="mock",
            context_window=4096,
            input_cost_per_million=0.1,
            output_cost_per_million=0.2,
            quality_score=0.62,
            latency_ms=120,
        ),
        ModelCapability(
            model_id="mock-large",
            provider="mock",
            context_window=16384,
            input_cost_per_million=1,
            output_cost_per_million=2,
            quality_score=0.9,
            latency_ms=420,
        ),
    ]
    engine = RoutingEngine(specs)
    rows: list[EvaluationRow] = []
    for fixture_name, base_request in synthetic_fixtures():
        for strategy in ("always-cheapest", "always-strongest", "rule-based"):
            request = base_request.model_copy(
                update={
                    "policy": "cost"
                    if strategy == "always-cheapest"
                    else "quality"
                    if strategy == "always-strongest"
                    else "balanced"
                }
            )
            started = time.perf_counter()
            result = engine.route(request)
            routing_latency = (time.perf_counter() - started) * 1000
            violations = sum(
                len(candidate.rejection_reasons)
                for candidate in result.candidates
                if candidate.eligible
            )
            rows.append(
                EvaluationRow(
                    strategy,
                    fixture_name,
                    result.selected_model,
                    result.estimated_cost_usd,
                    result.expected_quality_score,
                    result.estimated_latency_ms,
                    violations,
                    result.selected_model is None,
                    routing_latency,
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON rows")
    args = parser.parse_args()
    rows = evaluate()
    print(
        json.dumps([asdict(row) for row in rows], indent=2)
        if args.json
        else (
            f"Evaluated {len(rows)} synthetic fixture-strategy rows; "
            "no real model observations were used."
        )
    )


if __name__ == "__main__":
    main()
