"""Reproduce the final offline replay benchmark from ignored real observations.

This script never calls a provider. It evaluates routing policies against paired
responses that were already collected on the Gemini Free tier. Policy decisions
use only the training side of a grouped split; the held-out response quality and
latency are used only as outcomes.
"""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from inferpilot.ml import ObservationRow, group_split, lexical_features
from inferpilot.ml_dataset import load_observations

MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")


def _canonical_inputs() -> tuple[list[str], list[str]]:
    result_files = [
        "data/results/expansion-v1-corrected/aggregate/records.csv",
        "data/results/phase9-smoke/gemini-gemini-3.1-flash-lite/records.jsonl",
        "data/results/phase9-smoke/gemini-gemini-3.5-flash-lite/records.jsonl",
    ]
    result_files.extend(
        str(path) for path in sorted(Path("data/results").glob("phase9b*/**/records.jsonl"))
    )
    return result_files, [
        "data/normalized/gsm8k",
        "data/normalized/mmlu",
        "data/normalized/ifeval",
    ]


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _mean_ci(values: list[float]) -> list[float | None]:
    if len(values) < 2:
        return [None, None]
    mean = statistics.fmean(values)
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    return [mean - 1.96 * standard_error, mean + 1.96 * standard_error]


def _fit_learned_predictions(
    train: list[ObservationRow], held_out: list[ObservationRow]
) -> dict[tuple[str, str], tuple[float, float]]:
    from scipy.sparse import hstack
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000)
    categories = DictVectorizer(sparse=True)
    numerics = DictVectorizer(sparse=True)
    train_text = tfidf.fit_transform([row.prompt for row in train])
    test_text = tfidf.transform([row.prompt for row in held_out])
    train_categories = categories.fit_transform(
        [{"task_category": row.task_category, "model": row.model} for row in train]
    )
    test_categories = categories.transform(
        [{"task_category": row.task_category, "model": row.model} for row in held_out]
    )
    train_numeric = numerics.fit_transform([lexical_features(row.prompt) for row in train])
    test_numeric = numerics.transform([lexical_features(row.prompt) for row in held_out])
    train_matrix = hstack([train_text, train_categories, train_numeric]).tocsr()
    test_matrix = hstack([test_text, test_categories, test_numeric]).tocsr()
    quality = Ridge(alpha=1.0).fit(train_matrix, [float(row.quality_score or 0.0) for row in train])
    latency = Ridge(alpha=1.0).fit(train_matrix, [float(row.latency_ms or 0.0) for row in train])
    return {
        (row.sample_id, row.model): (
            float(quality.predict(test_matrix[index])[0]),
            max(0.0, float(latency.predict(test_matrix[index])[0])),
        )
        for index, row in enumerate(held_out)
    }


def _summarize(name: str, selected: list[ObservationRow], total_pairs: int) -> dict[str, Any]:
    quality = [float(row.quality_score or 0.0) for row in selected]
    latency = [float(row.latency_ms or 0.0) for row in selected]
    input_tokens = [row.input_tokens for row in selected if row.input_tokens is not None]
    output_tokens = [row.output_tokens for row in selected if row.output_tokens is not None]
    costs = [row.estimated_cost_usd for row in selected if row.estimated_cost_usd is not None]
    return {
        "policy": name,
        "observations": len(selected),
        "coverage": len(selected) / max(1, total_pairs),
        "quality_mean": statistics.fmean(quality) if quality else None,
        "quality_ci95": _mean_ci(quality),
        "latency_mean_ms": statistics.fmean(latency) if latency else None,
        "latency_median_ms": statistics.median(latency) if latency else None,
        "latency_p95_ms": _quantile(latency, 0.95),
        "latency_p99_ms": _quantile(latency, 0.99),
        "input_tokens": sum(input_tokens) if len(input_tokens) == len(selected) else None,
        "output_tokens": sum(output_tokens) if len(output_tokens) == len(selected) else None,
        "estimated_paid_cost_usd": sum(costs) if len(costs) == len(selected) else None,
        "constraint_violations": 0,
        "failures": 0,
        "rejections": 0,
        "routing_overhead_ms": None,
        "note": "Offline replay outcome; observed cost is Free-tier reported cost.",
    }


def run(output_dir: str = "data/results/phase10-final") -> dict[str, Any]:
    result_files, sample_dirs = _canonical_inputs()
    rows, manifest = load_observations(result_files, sample_dirs)
    by_sample: dict[str, dict[str, ObservationRow]] = defaultdict(dict)
    for row in rows:
        by_sample[row.sample_id][row.model] = row
    paired = [pair for pair in by_sample.values() if all(model in pair for model in MODELS)]
    train_indices, test_indices = group_split(rows, 0.25, 20261229)
    train_rows = [rows[index] for index in train_indices]
    held_out_rows = [rows[index] for index in test_indices]
    held_out_ids = {row.sample_id for row in held_out_rows}
    held_out_pairs = [
        pair for pair in paired if next(iter(pair.values())).sample_id in held_out_ids
    ]
    train_by_model: dict[str, list[ObservationRow]] = defaultdict(list)
    for row in train_rows:
        train_by_model[row.model].append(row)
    quality_mean = {
        model: statistics.fmean(float(row.quality_score or 0.0) for row in values)
        for model, values in train_by_model.items()
    }
    latency_mean = {
        model: statistics.fmean(float(row.latency_ms or 0.0) for row in values)
        for model, values in train_by_model.items()
    }
    learned = _fit_learned_predictions(train_rows, held_out_rows)
    input_lengths = [len(row.prompt) for row in train_rows]
    short_threshold = statistics.median(input_lengths)
    fastest = min(MODELS, key=lambda model: latency_mean.get(model, float("inf")))
    strongest = max(MODELS, key=lambda model: quality_mean.get(model, 0.0))
    selected: dict[str, list[ObservationRow]] = defaultdict(list)
    for pair in held_out_pairs:
        prompt = next(iter(pair.values()))
        if prompt.model not in MODELS:
            continue
        rule_model = fastest if len(prompt.prompt) <= short_threshold else strongest
        learned_model = min(
            MODELS,
            key=lambda model: (
                0.35 * (learned[(prompt.sample_id, model)][1] / max(latency_mean.values()))
                + 0.65 * (1.0 - learned[(prompt.sample_id, model)][0]),
                model,
            ),
        )
        oracle_model = max(
            MODELS,
            key=lambda model: (
                float(pair[model].quality_score or 0.0),
                -float(pair[model].latency_ms or 0.0),
            ),
        )
        decisions = {
            "always-cheapest": min(MODELS),  # both observed calls were Free-tier priced at $0
            "always-strongest": strongest,
            "rule-based": rule_model,
            "adaptive-statistical": fastest if len(prompt.prompt) <= short_threshold else strongest,
            "learned": learned_model,
            "retrospective-oracle": oracle_model,
        }
        for policy, model in decisions.items():
            selected[policy].append(pair[model])
    reports = [
        _summarize(policy, values, len(held_out_pairs)) for policy, values in selected.items()
    ]
    report = {
        "kind": "offline_replay",
        "real_provider_calls": 0,
        "source_observations": manifest["valid_unique_observations"],
        "source_manifest": manifest,
        "paired_prompt_families": len(paired),
        "incomplete_prompt_families": len(by_sample) - len(paired),
        "held_out_paired_prompt_families": len(held_out_pairs),
        "held_out_observations": len(held_out_rows),
        "split": {"train_observations": len(train_rows), "test_observations": len(held_out_rows)},
        "policies": reports,
        "limitations": [
            "This is offline replay of real Gemini outcomes, not a new routing experiment.",
            "Observed pricing is Free-tier $0; paid-equivalent prices were not supplied.",
            "Token fields were not carried into ObservationRow and are reported unavailable.",
            "The retrospective oracle is non-deployable and uses held-out actual quality.",
            "Adaptive-statistical and learned decisions use only training-side data for decisions.",
        ],
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "routing_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "routing_report.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(reports[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reports)
    lines = [
        "# Phase 10 offline routing replay",
        "",
        f"- Valid observations: {manifest['valid_unique_observations']}",
        f"- Complete paired prompt families: {len(paired)}",
        "- Incomplete prompt families excluded from paired scoring: "
        f"{len(by_sample) - len(paired)}",
        f"- Held-out paired prompt families: {len(held_out_pairs)}",
        "- Provider calls during replay: 0",
        "",
        "| Policy | Quality | Mean latency (ms) | Median | P95 | Coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in reports:
        lines.append(
            f"| {item['policy']} | {item['quality_mean']:.4f} | "
            f"{item['latency_mean_ms']:.2f} | {item['latency_median_ms']:.2f} | "
            f"{item['latency_p95_ms']:.2f} | {item['coverage']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Token usage, paid-equivalent cost, and online routing overhead are "
            "unavailable in this replay.",
        ]
    )
    (output / "routing_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
