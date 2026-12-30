"""Build leakage-aware ML observations from sanitized benchmark records."""

import csv
import json
from pathlib import Path
from typing import Any

from inferpilot.ml import ObservationRow, dataset_fingerprint, derive_complexity_label


def _sample_index(sample_dirs: list[str]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for directory in sample_dirs:
        for path in sorted(Path(directory).glob("*.jsonl")):
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        sample = json.loads(line)
                        index[str(sample["sample_id"])] = sample
    return index


def _records(path: str) -> list[dict[str, Any]]:
    if path.endswith(".csv"):
        with Path(path).open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _optional_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    return int(float(str(value)))


def _optional_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    return float(str(value))


def load_observations(
    record_files: list[str], sample_dirs: list[str]
) -> tuple[list[ObservationRow], dict[str, Any]]:
    samples = _sample_index(sample_dirs)
    deduplicated: dict[tuple[str, str, str], ObservationRow] = {}
    input_records = 0
    excluded = {"failed": 0, "missing_sample": 0, "missing_labels": 0}
    for path in record_files:
        for record in _records(path):
            input_records += 1
            if str(record.get("success", "")).lower() not in {"true", "1"}:
                excluded["failed"] += 1
                continue
            sample = samples.get(str(record.get("sample_id")))
            if sample is None:
                excluded["missing_sample"] += 1
                continue
            quality = record.get("quality_score")
            latency = record.get("latency_ms")
            if quality in (None, "") or latency in (None, ""):
                excluded["missing_labels"] += 1
                continue
            row = ObservationRow(
                sample_id=str(record["sample_id"]),
                prompt=str(sample["prompt"]),
                prompt_family=str(sample.get("prompt_family") or record["sample_id"]),
                task_category=str(
                    sample.get("task_category") or sample.get("dataset") or "unknown"
                ),
                model=str(record["model"]),
                quality_score=float(str(quality)),
                latency_ms=float(str(latency)),
                complexity_label=derive_complexity_label(
                    str(sample["prompt"]),
                    str(sample.get("task_category") or "unknown"),
                    int(sample.get("input_tokens") or 0),
                    sample.get("difficulty"),
                ),
                input_tokens=_optional_int(record.get("input_tokens")),
                output_tokens=_optional_int(record.get("output_tokens")),
                estimated_cost_usd=_optional_float(record.get("estimated_cost_usd")),
            )
            deduplicated[(row.sample_id, row.model, str(record.get("provider", "")))] = row
    rows = sorted(deduplicated.values(), key=lambda item: (item.sample_id, item.model))
    manifest = {
        "input_records": input_records,
        "valid_unique_observations": len(rows),
        "excluded": excluded,
        "dataset_fingerprint": dataset_fingerprint(rows),
        "sample_ids": sorted({row.sample_id for row in rows}),
        "models": sorted({row.model for row in rows}),
        "task_categories": sorted({row.task_category for row in rows}),
        "complexity_labels": {
            label: sum(row.complexity_label == label for row in rows)
            for label in ("easy", "medium", "hard")
        },
    }
    return rows, manifest
