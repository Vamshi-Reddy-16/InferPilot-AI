"""Unified evaluation record schema."""

import hashlib
import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field


class EvaluationSample(BaseModel):
    sample_id: str
    dataset: str
    task_category: str
    prompt: str
    reference_answer: Optional[str] = None
    choices: list[str] = Field(default_factory=list)
    difficulty: Optional[str] = None
    split: str
    source: str
    license: str
    evaluation_method: str
    prompt_family: str
    input_tokens: Optional[int] = None
    tokenizer_provenance: str = "heuristic:characters/4"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluationSample":
        prompt = str(data.get("prompt") or data.get("question") or data.get("instruction") or "")
        sample_id = str(
            data.get("sample_id")
            or data.get("id")
            or data.get("task_id")
            or hashlib.sha256(prompt.encode()).hexdigest()[:16]
        )
        return cls(
            sample_id=sample_id,
            dataset=str(data["dataset"]),
            task_category=str(data["task_category"]),
            prompt=prompt,
            reference_answer=data.get("reference_answer")
            or data.get("answer")
            or data.get("target"),
            choices=[str(choice) for choice in data.get("choices", [])],
            difficulty=data.get("difficulty"),
            split=str(data.get("split", "test")),
            source=str(data["source"]),
            license=str(data["license"]),
            evaluation_method=str(data["evaluation_method"]),
            prompt_family=str(
                data.get("prompt_family") or re.sub(r"\W+", " ", prompt.lower())[:80]
            ),
            input_tokens=max(1, (len(prompt) + 3) // 4),
            tokenizer_provenance=str(data.get("tokenizer_provenance", "heuristic:characters/4")),
            metadata=dict(data.get("metadata", {})),
        )


def sample_fingerprint(sample: EvaluationSample) -> str:
    normalized = " ".join(sample.prompt.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def to_jsonl(samples: list[EvaluationSample], path: str) -> None:
    with open(path, "w", encoding="utf-8") as output:
        for sample in samples:
            output.write(json.dumps(sample.model_dump(mode="json"), ensure_ascii=False) + "\n")
