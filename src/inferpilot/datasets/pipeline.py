"""Acquisition and deterministic preparation helpers."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from inferpilot.datasets.manifest import DATASETS, DatasetSpec
from inferpilot.datasets.schema import EvaluationSample, sample_fingerprint, to_jsonl


def dataset_spec(key: str) -> DatasetSpec:
    for spec in DATASETS:
        if spec.key == key:
            return spec
    raise KeyError(key)


def load_huggingface(key: str, cache_dir: str) -> list[EvaluationSample]:
    """Load a declared dataset; the optional datasets package performs the download."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install the 'datasets' optional dependency to download evaluation data"
        ) from exc
    spec = dataset_spec(key)
    dataset = load_dataset(
        spec.hub_id, spec.config, split=spec.split, revision=spec.revision, cache_dir=cache_dir
    )
    samples: list[EvaluationSample] = []
    for row in dataset:
        data: dict[str, Any] = dict(row)
        if key == "gsm8k":
            data.update(
                {
                    "prompt": data["question"],
                    "reference_answer": data["answer"].split("####")[-1].strip(),
                }
            )
        elif key == "mmlu":
            choices = [str(choice) for choice in data["choices"]]
            choice_prompt = "\n".join(
                f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices)
            )
            data.update(
                {
                    "prompt": f"{data['question']}\n{choice_prompt}\nAnswer with the letter only.",
                    "reference_answer": chr(65 + int(data["answer"])),
                    "choices": choices,
                }
            )
        elif key == "humaneval":
            data.update(
                {
                    "prompt": data["prompt"],
                    "reference_answer": data.get("test"),
                    "sample_id": data["task_id"],
                    "metadata": {
                        "test": data.get("test", ""),
                        "entry_point": data.get("entry_point", ""),
                    },
                }
            )
        elif key == "ifeval":
            data.update(
                {
                    "prompt": data.get("prompt", data.get("instruction", "")),
                    "reference_answer": json.dumps(data.get("kwargs", {}), sort_keys=True),
                    "sample_id": str(data.get("key", data.get("id", ""))),
                }
            )
        data.update(
            {
                "dataset": key,
                "task_category": spec.task_category,
                "split": spec.split,
                "source": spec.source_url,
                "license": spec.license,
                "evaluation_method": spec.evaluation_method,
            }
        )
        samples.append(EvaluationSample.from_dict(data))
    return samples


def deduplicate(samples: list[EvaluationSample]) -> tuple[list[EvaluationSample], list[str]]:
    seen: set[str] = set()
    duplicates: list[str] = []
    unique: list[EvaluationSample] = []
    for sample in samples:
        fingerprint = sample_fingerprint(sample)
        if fingerprint in seen:
            duplicates.append(sample.sample_id)
        else:
            seen.add(fingerprint)
            unique.append(sample)
    return unique, duplicates


def deterministic_split(
    samples: list[EvaluationSample], seed: int = 20261228
) -> dict[str, list[EvaluationSample]]:
    """Split by prompt family so related prompts cannot cross partitions."""
    groups: dict[str, list[EvaluationSample]] = {}
    for sample in samples:
        groups.setdefault(sample.prompt_family, []).append(sample)
    families = list(groups)
    random.Random(seed).shuffle(families)
    total = len(samples)
    targets = {"train": int(total * 0.8), "validation": int(total * 0.1), "test": total}
    output: dict[str, list[EvaluationSample]] = {"train": [], "validation": [], "test": []}
    for family in families:
        destination = (
            "train"
            if len(output["train"]) < targets["train"]
            else "validation"
            if len(output["validation"]) < targets["validation"]
            else "test"
        )
        output[destination].extend(groups[family])
    return output


def validate_and_write(
    samples: list[EvaluationSample], output_dir: str, seed: int = 20261228
) -> dict[str, object]:
    unique, duplicate_ids = deduplicate(samples)
    splits = deterministic_split(unique, seed)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        for row in rows:
            row.split = split
        to_jsonl(rows, str(destination / f"{split}.jsonl"))
    return {
        "seed": seed,
        "input_samples": len(samples),
        "unique_samples": len(unique),
        "duplicates": duplicate_ids,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in destination.glob("*.jsonl")
        },
    }
