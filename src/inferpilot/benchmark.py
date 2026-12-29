"""End-to-end, reproducible Phase 3 benchmark command line interface."""

import argparse
import asyncio
import csv
import hashlib
import json
import random
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inferpilot.benchmarking import summarize, summarize_by
from inferpilot.config import Settings
from inferpilot.datasets.manifest import DATASETS, DatasetSpec
from inferpilot.datasets.pipeline import load_huggingface, validate_and_write
from inferpilot.datasets.schema import EvaluationSample, from_jsonl, jsonl_checksum
from inferpilot.evaluation.batch import BatchRunner, InferenceRecord, load_records
from inferpilot.models import ChatMessage, RouteConstraints, RouteRequest
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.gemini import GeminiProvider
from inferpilot.providers.ollama import OllamaProvider
from inferpilot.providers.openai import OpenAIProvider
from inferpilot.routing import RoutingEngine


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parse_models(value: str) -> list[str]:
    return [model.strip() for model in value.split(",") if model.strip()]


def configured_providers(settings: Settings) -> list[InferenceProvider]:
    """Build only explicitly configured real providers; never add a mock implicitly."""
    return [
        OpenAIProvider(
            settings.openai_api_key,
            settings.openai_base_url,
            _parse_models(settings.openai_models),
        ),
        GeminiProvider(settings.gemini_api_key, _parse_models(settings.gemini_models)),
        OllamaProvider(settings.ollama_base_url, _parse_models(settings.ollama_models)),
    ]


async def provider_availability(providers: list[InferenceProvider]) -> list[dict[str, Any]]:
    statuses = []
    for provider in providers:
        status = await provider.status()
        statuses.append(status.model_dump(mode="json"))
    return statuses


def select_samples(
    samples: list[EvaluationSample],
    split: str,
    sample_ids: set[str] | None,
    excluded_sample_ids: set[str] | None,
    limit: int | None,
    seed: int,
) -> list[EvaluationSample]:
    selected = [sample for sample in samples if sample.split == split]
    if sample_ids:
        selected = [sample for sample in selected if sample.sample_id in sample_ids]
    if excluded_sample_ids:
        selected = [sample for sample in selected if sample.sample_id not in excluded_sample_ids]
    if limit is not None:
        random.Random(seed).shuffle(selected)
        selected = selected[:limit]
    return selected


def _sample_file(path: Path, dataset: str, split: str, seed: int, limit: int | None) -> Path:
    if path.is_file():
        return path
    candidate = path / f"{split}.jsonl"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"normalized samples not found at {candidate}; run the dataset download first"
    )


def _excluded_sample_ids(paths: list[str]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        for record in load_records(path):
            if record.success:
                excluded.add(record.sample_id)
    return excluded


def _pricing_for(model: str, settings: Settings) -> dict[str, Any]:
    try:
        pricing = json.loads(settings.pricing_json or "{}")
        return dict(pricing.get(model, {}))
    except json.JSONDecodeError:
        return {}


def _pricing_rates(settings: Settings, model: str) -> tuple[float | None, float | None]:
    pricing = _pricing_for(model, settings)
    return pricing.get("input_cost_per_million"), pricing.get("output_cost_per_million")


def _provenance(
    spec: DatasetSpec,
    samples: list[EvaluationSample],
    provider: InferenceProvider,
    model: str,
    settings: Settings,
    seed: int,
    split: str,
    generation: dict[str, Any],
    normalized_checksum: str,
) -> dict[str, Any]:
    return {
        "schema_version": "phase3b-1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "evaluation_code_version": "phase3b-1",
        "dataset": {
            "key": spec.key,
            "hub_id": spec.hub_id,
            "revision": spec.revision,
            "split": split,
            "sample_count": len(samples),
            "sample_ids": [sample.sample_id for sample in samples],
            "sample_checksum": jsonl_checksum(samples),
            "normalized_file_checksum": normalized_checksum,
        },
        "provider": provider.name,
        "model": model,
        "generation_parameters": generation,
        "pricing": _pricing_for(model, settings),
        "seed": seed,
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_reports(
    records: list[InferenceRecord], provenance: dict[str, Any], output_dir: str
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary = summarize(records, str(provenance.get("strategy", "fixed-model")))
    by_model = summarize_by(records, "model")
    summaries = {
        "provenance": provenance,
        "actual_measurements": True,
        "records": len(records),
        "summary": summary,
        "by_model": by_model,
        "by_task": summarize_by(records, "dataset"),
        "by_strategy": summarize_by(records, "strategy"),
    }
    _write_json(destination / "report.json", summaries)
    with (destination / "records.csv").open("w", newline="", encoding="utf-8") as output:
        rows = [asdict(record) for record in records]
        fields = list(rows[0]) if rows else list(InferenceRecord.__dataclass_fields__)
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "# InferPilot-AI Benchmark Report",
        "",
        "**Measurement type:** actual provider measurements",
        f"**Git commit:** `{provenance.get('git_commit', 'unknown')}`",
        f"**Samples:** {len(records)}",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "coverage",
        "failures",
        "evaluator_failures",
        "incorrect_answers",
        "mean_quality",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "successful_input_tokens",
        "successful_output_tokens",
        "successful_total_tokens",
        "total_inference_cost_usd",
        "cost_per_successful_request_usd",
        "constraint_violations",
    ):
        markdown.append(f"| {key} | {summary.get(key)} |")
    markdown.extend(["", "## By model", "", "```json", json.dumps(by_model, indent=2), "```", ""])
    (destination / "report.md").write_text("\n".join(markdown), encoding="utf-8")


async def run_benchmark(args: argparse.Namespace) -> int:
    settings = Settings()
    spec = next(item for item in DATASETS if item.key == args.dataset)
    sample_root = Path(args.samples)
    if args.download:
        normalized_dir = sample_root if sample_root.suffix == "" else sample_root.parent
        normalized_dir.mkdir(parents=True, exist_ok=True)
        report = validate_and_write(
            load_huggingface(args.dataset, args.cache_dir), str(normalized_dir), args.seed
        )
        print(json.dumps({"dataset_download": report}, indent=2))
    sample_path = _sample_file(sample_root, args.dataset, args.split, args.seed, args.limit)
    normalized_checksum = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    samples = select_samples(
        from_jsonl(str(sample_path)),
        args.split,
        set(args.sample_id) if args.sample_id else None,
        _excluded_sample_ids(args.exclude_records),
        args.limit,
        args.seed,
    )
    if not samples:
        raise ValueError("sample selection is empty")
    providers = configured_providers(settings)
    if args.provider:
        providers = [provider for provider in providers if provider.name in args.provider]
    if not providers:
        raise RuntimeError(
            "No real providers configured. Set INFERPILOT_OPENAI_API_KEY and "
            "INFERPILOT_OPENAI_MODELS, INFERPILOT_GEMINI_API_KEY and INFERPILOT_GEMINI_MODELS, "
            "or INFERPILOT_OLLAMA_MODELS."
        )
    availability = await provider_availability(providers)
    print(json.dumps({"provider_availability": availability}, indent=2))
    records: list[InferenceRecord] = []
    healthy_providers = []
    for provider in providers:
        status = next(item for item in availability if item["provider"] == provider.name)
        if status["status"] != "healthy":
            continue
        healthy_providers.append(provider)
        model_ids = _parse_models(
            settings.openai_models
            if provider.name == "openai"
            else settings.gemini_models
            if provider.name == "gemini"
            else settings.ollama_models
        )
        if args.model:
            model_ids = [model for model in model_ids if model in args.model]
        for model in model_ids:
            if args.strategy == "rule-based":
                continue
            generation = {
                "max_output_tokens": args.max_output_tokens,
                "timeout_seconds": args.timeout_seconds,
            }
            provenance = _provenance(
                spec,
                samples,
                provider,
                model,
                settings,
                args.seed,
                args.split,
                generation,
                normalized_checksum,
            )
            input_rate, output_rate = _pricing_rates(settings, model)
            model_dir = Path(args.output) / f"{provider.name}-{model.replace('/', '_')}"
            result_path = model_dir / "records.jsonl"
            runner = BatchRunner(
                provider,
                model,
                str(result_path),
                concurrency=args.concurrency,
                max_requests=args.max_requests,
                budget_usd=args.budget_usd,
                strategy="fixed-model",
                seed=args.seed,
                max_output_tokens=args.max_output_tokens,
                timeout_seconds=args.timeout_seconds,
                max_latency_ms=args.max_latency_ms,
                input_cost_per_million=input_rate,
                output_cost_per_million=output_rate,
                free_tier=args.free_tier,
                inter_request_delay_seconds=args.inter_request_delay_seconds,
                retry_failures=args.retry_failures,
                max_provider_retries=args.max_provider_retries,
                retry_backoff_seconds=args.retry_backoff_seconds,
            )
            await runner.run(samples, f"{args.run_id}-{provider.name}-{model}")
            model_records = load_records(str(result_path))
            _write_json(model_dir / "manifest.json", provenance)
            write_reports(model_records, provenance, str(model_dir))
            records.extend(model_records)
    if args.strategy in ("rule-based", "both"):
        capabilities = [cap for provider in healthy_providers for cap in provider.capabilities()]
        engine = RoutingEngine(capabilities)
        assignments: dict[tuple[str, str], list[EvaluationSample]] = {}
        provider_by_name = {provider.name: provider for provider in healthy_providers}
        for sample in samples:
            route = engine.route(
                RouteRequest(
                    messages=[ChatMessage(role="user", content=sample.prompt)],
                    constraints=RouteConstraints(max_output_tokens=args.max_output_tokens),
                )
            )
            if not route.selected_model or not route.selected_provider:
                continue
            assignments.setdefault((route.selected_provider, route.selected_model), []).append(
                sample
            )
        for (provider_name, model), assigned in assignments.items():
            provider = provider_by_name[provider_name]
            generation = {
                "max_output_tokens": args.max_output_tokens,
                "timeout_seconds": args.timeout_seconds,
            }
            provenance = _provenance(
                spec,
                assigned,
                provider,
                model,
                settings,
                args.seed,
                args.split,
                generation,
                normalized_checksum,
            )
            input_rate, output_rate = _pricing_rates(settings, model)
            model_dir = Path(args.output) / f"rule-based-{provider.name}-{model.replace('/', '_')}"
            result_path = model_dir / "records.jsonl"
            runner = BatchRunner(
                provider,
                model,
                str(result_path),
                concurrency=args.concurrency,
                max_requests=args.max_requests,
                budget_usd=args.budget_usd,
                strategy="rule-based",
                seed=args.seed,
                max_output_tokens=args.max_output_tokens,
                timeout_seconds=args.timeout_seconds,
                max_latency_ms=args.max_latency_ms,
                input_cost_per_million=input_rate,
                output_cost_per_million=output_rate,
                free_tier=args.free_tier,
                inter_request_delay_seconds=args.inter_request_delay_seconds,
                retry_failures=args.retry_failures,
                max_provider_retries=args.max_provider_retries,
                retry_backoff_seconds=args.retry_backoff_seconds,
            )
            await runner.run(assigned, f"{args.run_id}-rule-based-{provider.name}-{model}")
            model_records = load_records(str(result_path))
            _write_json(model_dir / "manifest.json", provenance)
            write_reports(model_records, provenance, str(model_dir))
            records.extend(model_records)
    if not records:
        raise RuntimeError("No healthy configured models were available for the benchmark")
    combined = _provenance(
        spec,
        samples,
        providers[0],
        "multiple",
        settings,
        args.seed,
        args.split,
        {},
        normalized_checksum,
    )
    combined["strategy"] = args.strategy
    write_reports(records, combined, args.output)
    print(
        json.dumps(
            {"records": len(records), "output": args.output, "actual_measurements": True}, indent=2
        )
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    providers = sub.add_parser("providers", help="check configured real-provider availability")
    providers.set_defaults(command_func=lambda args: asyncio.run(_providers_command()))
    run = sub.add_parser("run", help="run a reproducible real-provider benchmark")
    run.add_argument("--dataset", choices=[item.key for item in DATASETS], required=True)
    run.add_argument("--samples", required=True, help="normalized JSONL file or directory")
    run.add_argument("--download", action="store_true", help="download the pinned dataset first")
    run.add_argument("--cache-dir", default="data/cache")
    run.add_argument("--split", default="test")
    run.add_argument("--sample-id", action="append")
    run.add_argument(
        "--exclude-records",
        action="append",
        default=[],
        help="checkpoint JSONL file; exclude sample IDs already observed successfully",
    )
    run.add_argument("--limit", type=int)
    run.add_argument("--seed", type=int, default=20261228)
    run.add_argument("--provider", action="append", choices=["openai", "gemini", "ollama"])
    run.add_argument("--model", action="append")
    run.add_argument(
        "--strategy", choices=["fixed-model", "rule-based", "both"], default="fixed-model"
    )
    run.add_argument("--output", default="data/results/benchmark")
    run.add_argument("--run-id", default="phase3b")
    run.add_argument("--concurrency", type=int, default=2)
    run.add_argument("--max-requests", type=int)
    run.add_argument("--budget-usd", type=float)
    run.add_argument(
        "--free-tier",
        action="store_true",
        help="treat verified free-tier generation as $0 for spending enforcement",
    )
    run.add_argument(
        "--inter-request-delay-seconds",
        type=float,
        default=6.0,
        help="minimum delay between requests; 6 seconds is conservative for free-tier RPM",
    )
    run.add_argument("--retry-failures", action="store_true")
    run.add_argument("--max-provider-retries", type=int, default=1)
    run.add_argument("--retry-backoff-seconds", type=float, default=5)
    run.add_argument("--max-output-tokens", type=int, default=512)
    run.add_argument("--timeout-seconds", type=float, default=60)
    run.add_argument("--max-latency-ms", type=float)
    run.set_defaults(command_func=lambda args: asyncio.run(run_benchmark(args)))
    args = parser.parse_args()
    raise SystemExit(args.command_func(args))


async def _providers_command() -> int:
    settings = Settings()
    print(json.dumps(await provider_availability(configured_providers(settings)), indent=2))
    return 0


if __name__ == "__main__":
    main()
