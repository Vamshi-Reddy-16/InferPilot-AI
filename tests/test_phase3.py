from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient

from inferpilot.api import create_app
from inferpilot.benchmarking import proportion_confidence_interval, summarize
from inferpilot.datasets.pipeline import deduplicate, deterministic_split
from inferpilot.datasets.schema import EvaluationSample
from inferpilot.evaluation.batch import BatchRunner, load_records
from inferpilot.evaluation.evaluators import (
    exact_match,
    math_answer_match,
    multiple_choice_accuracy,
    safe_code_execution,
)
from inferpilot.providers.mock import default_providers


def sample(sample_id: str, prompt: str, category: str = "general") -> EvaluationSample:
    return EvaluationSample(
        sample_id=sample_id,
        dataset="fixture",
        task_category=category,
        prompt=prompt,
        reference_answer="42",
        split="test",
        source="fixture",
        license="MIT",
        evaluation_method="exact_match",
        prompt_family=prompt.split()[0],
    )


def test_dataset_dedup_and_grouped_split() -> None:
    unique, duplicates = deduplicate(
        [sample("1", "family alpha"), sample("2", "family alpha"), sample("3", "family beta")]
    )
    assert len(unique) == 2
    assert duplicates == ["2"]
    splits = deterministic_split([sample(str(i), f"family-{i}") for i in range(10)], seed=7)
    assert {item.prompt_family for rows in splits.values() for item in rows} == {
        f"family-{i}" for i in range(10)
    }


def test_objective_evaluators_and_safe_code() -> None:
    assert exact_match(" Answer 42 ", "answer 42") == 1
    assert math_answer_match("The answer is #### 42", "42") == 1
    assert multiple_choice_accuracy("The answer is B", "B") == 1
    assert (
        safe_code_execution(
            "def add(a, b):\n    return a + b", "def check(fn):\n    assert fn(2, 3) == 5", "add"
        )
        == 1
    )
    assert safe_code_execution("raise RuntimeError()", "def check(fn):\n    pass", "x") == 0


@pytest.mark.asyncio
async def test_batch_runner_checkpoint_and_benchmark_summary() -> None:
    provider = default_providers()[0]
    samples = [sample("1", "first"), sample("2", "second")]
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "results.jsonl")
        runner = BatchRunner(provider, "mock-small", path, concurrency=2)
        first = await runner.run(samples, "run-1")
        second = await runner.run(samples, "run-1")
        assert len(first) == 2
        assert second == []
        records = load_records(path)
        summary = summarize(records, "rule-based")
        assert summary["requests"] == 2
        assert summary["coverage"] == 1


def test_streaming_sse_and_openai_deviation() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "stream me"}], "stream": True},
    )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert response.headers["content-type"].startswith("text/event-stream")


def test_oracle_is_explicitly_non_deployable() -> None:
    assert summarize([], "retrospective-oracle")["oracle_non_deployable"] is True
    assert proportion_confidence_interval(8, 10) is not None
