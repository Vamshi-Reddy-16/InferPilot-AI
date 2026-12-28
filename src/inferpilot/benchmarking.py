"""Benchmark aggregation with explicit oracle labeling."""

import math
import statistics
from typing import Any

from inferpilot.evaluation.batch import InferenceRecord


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def proportion_confidence_interval(successes: int, total: int) -> tuple[float, float] | None:
    """Wilson 95% interval for a binary objective metric."""
    if total == 0:
        return None
    z = 1.96
    center = (successes + z * z / 2) / (total + z * z)
    radius = z * math.sqrt(successes * (total - successes) / total + z * z / 4) / (total + z * z)
    return max(0.0, center - radius), min(1.0, center + radius)


def summarize(records: list[InferenceRecord], strategy: str) -> dict[str, Any]:
    successful = [record for record in records if record.success]
    latencies = [record.latency_ms for record in successful if record.latency_ms is not None]
    qualities = [record.quality_score for record in successful if record.quality_score is not None]
    total_cost = sum(record.estimated_cost_usd or 0 for record in records)
    return {
        "strategy": strategy,
        "oracle_non_deployable": strategy == "retrospective-oracle",
        "requests": len(records),
        "coverage": len(successful) / len(records) if records else None,
        "coverage_95_ci": proportion_confidence_interval(len(successful), len(records)),
        "failures": len(records) - len(successful),
        "mean_quality": statistics.mean(qualities) if qualities else None,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 0.95),
        "total_inference_cost_usd": total_cost,
        "cost_per_successful_request_usd": total_cost / len(successful) if successful else None,
    }
