import pytest

from inferpilot.learned import LearnedEstimator
from inferpilot.ml import (
    ObservationRow,
    TrainingBlockedError,
    dataset_fingerprint,
    derive_complexity_label,
    group_split,
    lexical_features,
    train,
)


def rows(count: int = 4) -> list[ObservationRow]:
    return [
        ObservationRow(
            sample_id=str(index),
            prompt=f"Prompt {index}",
            prompt_family=f"family-{index % 2}",
            task_category="knowledge",
            model="model-a",
            quality_score=0.5,
            latency_ms=100 + index,
            complexity_label="easy" if index % 2 else "hard",
        )
        for index in range(count)
    ]


def test_phase4_features_and_group_split_are_deterministic() -> None:
    features = lexical_features("What is 2 + 2?", 5)
    assert features["input_tokens"] == 5
    first = group_split(rows(), 0.5, 7)
    assert first == group_split(rows(), 0.5, 7)
    assert set(first[0]).isdisjoint(first[1])
    assert dataset_fingerprint(rows()) == dataset_fingerprint(rows())


def test_training_blocks_without_sufficient_real_observations(tmp_path: object) -> None:
    with pytest.raises(TrainingBlockedError, match="at least 200"):
        train(rows(), str(tmp_path))


def test_complexity_labels_are_reproducible_heuristic_proxies() -> None:
    assert derive_complexity_label("What is 2 + 2?", "mathematical_reasoning", 5) == "easy"
    assert derive_complexity_label("long prompt", "knowledge_reasoning", 100) == "medium"
    assert derive_complexity_label("anything", "knowledge_reasoning", 1, "hard") == "hard"


def test_learned_routing_artifact_missing_is_safe() -> None:
    assert LearnedEstimator.load("/does/not/exist/models.joblib") is None
