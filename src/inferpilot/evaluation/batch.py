"""Resumable bounded-concurrency real-provider evaluation runner."""

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, cast

from inferpilot.datasets.schema import EvaluationSample
from inferpilot.evaluation.evaluators import evaluate_sample
from inferpilot.models import ChatMessage
from inferpilot.providers.base import InferenceProvider
from inferpilot.providers.errors import ProviderError


@dataclass(frozen=True)
class InferenceRecord:
    run_id: str
    sample_id: str
    dataset: str
    model: str
    provider: str
    prediction: Optional[str]
    quality_score: Optional[float]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    latency_ms: Optional[float]
    estimated_cost_usd: Optional[float]
    success: bool
    error_classification: Optional[str]
    created_at: str
    strategy: str = "fixed-model"
    evaluator_error_classification: Optional[str] = None
    constraint_violations: int = 0
    generation_parameters: Optional[dict[str, object]] = None


class BatchRunner:
    def __init__(
        self,
        provider: InferenceProvider,
        model: str,
        output_path: str,
        concurrency: int = 4,
        max_requests: Optional[int] = None,
        budget_usd: Optional[float] = None,
        strategy: str = "fixed-model",
        seed: int = 20261228,
        max_output_tokens: int = 512,
        timeout_seconds: float = 60,
        max_latency_ms: Optional[float] = None,
        input_cost_per_million: Optional[float] = None,
        output_cost_per_million: Optional[float] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.output_path = Path(output_path)
        self.concurrency = max(1, concurrency)
        self.max_requests = max_requests
        self.budget_usd = budget_usd
        self.strategy = strategy
        self.seed = seed
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_latency_ms = max_latency_ms
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million
        self._spent = 0.0
        self._reserved = 0.0
        self._lock = asyncio.Lock()

    def _completed(self) -> set[str]:
        if not self.output_path.exists():
            return set()
        with self.output_path.open(encoding="utf-8") as source:
            return {json.loads(line)["sample_id"] for line in source if line.strip()}

    async def run(self, samples: list[EvaluationSample], run_id: str) -> list[InferenceRecord]:
        completed = self._completed()
        pending = [sample for sample in samples if sample.sample_id not in completed]
        if self.max_requests is not None:
            pending = pending[: self.max_requests]
        semaphore = asyncio.Semaphore(self.concurrency)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[InferenceRecord] = []

        if self.budget_usd is not None and (
            self.input_cost_per_million is None or self.output_cost_per_million is None
        ):
            raise ValueError(
                "budget_usd requires input_cost_per_million and output_cost_per_million pricing"
            )

        async def execute(sample: EvaluationSample) -> None:
            async with semaphore:
                estimated_request_cost = (
                    (sample.input_tokens or max(1, (len(sample.prompt) + 3) // 4))
                    * (self.input_cost_per_million or 0)
                    + self.max_output_tokens * (self.output_cost_per_million or 0)
                ) / 1_000_000
                async with self._lock:
                    if (
                        self.budget_usd is not None
                        and self._spent + self._reserved + estimated_request_cost > self.budget_usd
                    ):
                        record = InferenceRecord(
                            run_id,
                            sample.sample_id,
                            sample.dataset,
                            self.model,
                            self.provider.name,
                            None,
                            None,
                            None,
                            None,
                            0,
                            None,
                            False,
                            "budget_exceeded",
                            datetime.now(timezone.utc).isoformat(),
                            self.strategy,
                            None,
                            0,
                            {
                                "max_output_tokens": self.max_output_tokens,
                                "timeout_seconds": self.timeout_seconds,
                            },
                        )
                        records.append(record)
                        with self.output_path.open("a", encoding="utf-8") as output:
                            output.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                        return
                    self._reserved += estimated_request_cost
                started = time.perf_counter()
                try:
                    result = await self.provider.complete(
                        self.model,
                        [ChatMessage(role="user", content=sample.prompt)],
                        self.max_output_tokens,
                        self.timeout_seconds,
                        f"{run_id}:{sample.sample_id}",
                    )
                    choice = cast(dict[str, Any], result.response.choices[0])
                    message = cast(dict[str, Any], choice.get("message", {}))
                    prediction = str(message.get("content", ""))
                    evaluator_error: Optional[str] = None
                    quality_score: Optional[float]
                    try:
                        quality_score = evaluate_sample(sample, prediction)
                    except Exception as exc:
                        quality_score = None
                        evaluator_error = type(exc).__name__
                    violations = int(
                        self.max_latency_ms is not None
                        and result.total_latency_ms > self.max_latency_ms
                    )
                    estimated_cost = result.estimated_cost_usd
                    if estimated_cost is None and self.input_cost_per_million is not None:
                        estimated_cost = (
                            (result.usage.input_tokens or 0) * self.input_cost_per_million
                            + (result.usage.output_tokens or 0)
                            * (self.output_cost_per_million or 0)
                        ) / 1_000_000
                    record = InferenceRecord(
                        run_id,
                        sample.sample_id,
                        sample.dataset,
                        self.model,
                        self.provider.name,
                        prediction,
                        quality_score,
                        result.usage.input_tokens,
                        result.usage.output_tokens,
                        result.total_latency_ms,
                        estimated_cost,
                        True,
                        None,
                        datetime.now(timezone.utc).isoformat(),
                        self.strategy,
                        evaluator_error,
                        violations,
                        {
                            "max_output_tokens": self.max_output_tokens,
                            "timeout_seconds": self.timeout_seconds,
                        },
                    )
                    async with self._lock:
                        self._spent += estimated_cost or estimated_request_cost
                        self._reserved -= estimated_request_cost
                except ProviderError as exc:
                    record = InferenceRecord(
                        run_id,
                        sample.sample_id,
                        sample.dataset,
                        self.model,
                        self.provider.name,
                        None,
                        None,
                        None,
                        None,
                        (time.perf_counter() - started) * 1000,
                        None,
                        False,
                        exc.classification,
                        datetime.now(timezone.utc).isoformat(),
                        self.strategy,
                        None,
                        0,
                        {
                            "max_output_tokens": self.max_output_tokens,
                            "timeout_seconds": self.timeout_seconds,
                        },
                    )
                    async with self._lock:
                        self._reserved -= estimated_request_cost
                with self.output_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                records.append(record)

        await asyncio.gather(*(execute(sample) for sample in pending))
        return records


def load_records(path: str) -> list[InferenceRecord]:
    with open(path, encoding="utf-8") as source:
        return [InferenceRecord(**json.loads(line)) for line in source if line.strip()]


def write_run_manifest(
    path: str,
    run_id: str,
    dataset_manifest: dict[str, object],
    model: str,
    provider: str,
    concurrency: int,
    max_requests: Optional[int],
    budget_usd: Optional[float],
    seed: int,
) -> None:
    manifest = {
        "run_id": run_id,
        "dataset_manifest": dataset_manifest,
        "provider": provider,
        "model": model,
        "concurrency": concurrency,
        "max_requests": max_requests,
        "budget_usd": budget_usd,
        "seed": seed,
    }
    with open(path, "w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")


def export_parquet(records: list[InferenceRecord], path: str) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Install the 'evaluation' optional dependency to export Parquet"
        ) from exc
    parquet.write_table(pa.Table.from_pylist([asdict(record) for record in records]), path)
