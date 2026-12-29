"""Validated observation schema for the future quality/latency prediction phase."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from inferpilot.datasets.schema import EvaluationSample
from inferpilot.evaluation.batch import InferenceRecord


class MLReadyObservation(BaseModel):
    """One leakage-aware model/sample observation; this module does not train models."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "phase4-observation-1"
    sample_id: str
    dataset: str
    task_category: str
    split: str
    prompt_family: str
    model: str
    provider: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    inference_success: bool
    quality_score: float | None = Field(default=None, ge=0, le=1)
    evaluator_failed: bool
    evaluator_error_classification: str | None = None
    constraint_violations: int = Field(default=0, ge=0)
    strategy: str
    seed: int
    created_at: datetime

    @classmethod
    def from_observation(
        cls, sample: EvaluationSample, record: InferenceRecord, seed: int
    ) -> "MLReadyObservation":
        return cls(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            task_category=sample.task_category,
            split=sample.split,
            prompt_family=sample.prompt_family,
            model=record.model,
            provider=record.provider,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            latency_ms=record.latency_ms,
            estimated_cost_usd=record.estimated_cost_usd,
            inference_success=record.success,
            quality_score=record.quality_score,
            evaluator_failed=record.evaluator_error_classification is not None,
            evaluator_error_classification=record.evaluator_error_classification,
            constraint_violations=record.constraint_violations,
            strategy=record.strategy,
            seed=seed,
            created_at=datetime.fromisoformat(record.created_at),
        )
