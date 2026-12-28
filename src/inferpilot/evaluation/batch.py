"""Resumable bounded-concurrency real-provider evaluation runner."""

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, cast

from inferpilot.datasets.schema import EvaluationSample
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


class BatchRunner:
    def __init__(
        self,
        provider: InferenceProvider,
        model: str,
        output_path: str,
        concurrency: int = 4,
        max_requests: Optional[int] = None,
        budget_usd: Optional[float] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.output_path = Path(output_path)
        self.concurrency = max(1, concurrency)
        self.max_requests = max_requests
        self.budget_usd = budget_usd
        self._spent = 0.0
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

        async def execute(sample: EvaluationSample) -> None:
            async with semaphore:
                async with self._lock:
                    if self.budget_usd is not None and self._spent >= self.budget_usd:
                        return
                started = time.perf_counter()
                try:
                    result = await self.provider.complete(
                        self.model,
                        [ChatMessage(role="user", content=sample.prompt)],
                        512,
                        60,
                        run_id,
                    )
                    choice = cast(dict[str, Any], result.response.choices[0])
                    message = cast(dict[str, Any], choice.get("message", {}))
                    prediction = str(message.get("content", ""))
                    record = InferenceRecord(
                        run_id,
                        sample.sample_id,
                        sample.dataset,
                        self.model,
                        self.provider.name,
                        prediction,
                        None,
                        result.usage.input_tokens,
                        result.usage.output_tokens,
                        result.total_latency_ms,
                        result.estimated_cost_usd,
                        True,
                        None,
                        datetime.now(timezone.utc).isoformat(),
                    )
                    async with self._lock:
                        self._spent += result.estimated_cost_usd or 0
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
                    )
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
