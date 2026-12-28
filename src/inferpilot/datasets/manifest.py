"""Pinned dataset manifest and download metadata."""

import json
from dataclasses import asdict, dataclass
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    hub_id: str
    revision: str
    config: Optional[str]
    split: str
    task_category: str
    license: str
    source_url: str
    evaluation_method: str
    redistribution: str


DATASETS = [
    DatasetSpec(
        "gsm8k",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "test",
        "mathematical_reasoning",
        "MIT",
        "https://huggingface.co/datasets/openai/gsm8k",
        "math_final_answer",
        "MIT permits redistribution with notice",
    ),
    DatasetSpec(
        "mmlu",
        "cais/mmlu",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "all",
        "test",
        "knowledge_reasoning",
        "MIT",
        "https://huggingface.co/datasets/cais/mmlu",
        "multiple_choice",
        "MIT permits redistribution with notice",
    ),
    DatasetSpec(
        "humaneval",
        "openai/openai_humaneval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        None,
        "test",
        "code_generation",
        "MIT",
        "https://huggingface.co/datasets/openai/openai_humaneval",
        "safe_code_execution",
        "MIT permits redistribution with notice; execute only in sandbox",
    ),
    DatasetSpec(
        "ifeval",
        "google/IFEval",
        "main",
        None,
        "train",
        "instruction_following",
        "Apache-2.0",
        "https://huggingface.co/datasets/google/IFEval",
        "instruction_checks",
        "Apache-2.0 permits redistribution with notice",
    ),
]


def manifest() -> dict[str, object]:
    return {
        "generated_at": date.today().isoformat(),
        "datasets": [asdict(spec) for spec in DATASETS],
    }


def write_manifest(path: str) -> None:
    with open(path, "w", encoding="utf-8") as output:
        json.dump(manifest(), output, indent=2)
        output.write("\n")
