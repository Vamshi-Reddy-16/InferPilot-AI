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
    evaluate_sample,
    exact_match,
    instruction_following_score,
    math_answer_match,
    multiple_choice_accuracy,
    safe_code_execution,
)
from inferpilot.evaluation.ml_schema import MLReadyObservation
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


def test_multiple_choice_sample_uses_labeled_choices() -> None:
    assert multiple_choice_accuracy("The answer is B", "B") == 1


def test_instruction_evaluator_handles_ifeval_constraint_lists() -> None:
    reference = '[{"forbidden_words": ["secret"]}, {"keyword": "banana"}]'
    assert instruction_following_score("banana is public", reference) == 1


def test_instruction_evaluator_handles_common_ifeval_constraints() -> None:
    reference = (
        '[{}, {"postscript_marker": "P.S."}, '
        '{"frequency": 2, "keyword": "sneaker", "relation": "at least"}, '
        '{"num_sections": 2, "section_spliter": "SECTION"}, '
        '{"let_frequency": 2, "let_relation": "at least", "letter": "a"}]'
    )
    assert (
        instruction_following_score("alpha sneaker sneaker P.S. banana SECTION beta", reference)
        == 1
    )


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


def test_evaluate_sample_supports_humaneval_metadata() -> None:
    code_sample = sample("code-1", "write add", "code_generation").model_copy(
        update={
            "evaluation_method": "safe_code_execution",
            "metadata": {
                "test": "def check(fn):\n    assert fn(2, 3) == 5",
                "entry_point": "add",
            },
        }
    )
    assert evaluate_sample(code_sample, "def add(a, b):\n    return a + b") == 1


def test_evaluate_sample_reports_invalid_evaluator_input() -> None:
    code_sample = sample("code-2", "write add", "code_generation").model_copy(
        update={"evaluation_method": "safe_code_execution", "metadata": {}}
    )
    with pytest.raises(ValueError, match="missing test code"):
        evaluate_sample(code_sample, "def add(a, b):\n    return a + b")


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


@pytest.mark.asyncio
async def test_batch_runner_records_quality_and_evaluator_failures() -> None:
    provider = default_providers()[0]
    invalid_code_sample = sample("invalid-code", "write code", "code_generation").model_copy(
        update={"evaluation_method": "safe_code_execution", "metadata": {}}
    )
    regular_sample = sample("regular", "ordinary")
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "results.jsonl")
        runner = BatchRunner(provider, "mock-small", path, concurrency=1)
        records = await runner.run([regular_sample, invalid_code_sample], "quality-run")
        by_id = {record.sample_id: record for record in records}
        assert by_id["regular"].quality_score == 0
        assert by_id["regular"].evaluator_error_classification is None
        assert by_id["invalid-code"].quality_score is None
        assert by_id["invalid-code"].evaluator_error_classification == "ValueError"


@pytest.mark.asyncio
async def test_batch_runner_enforces_budget_with_rejection_records() -> None:
    provider = default_providers()[0]
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "results.jsonl")
        runner = BatchRunner(
            provider,
            "mock-small",
            path,
            concurrency=2,
            budget_usd=0,
            input_cost_per_million=1,
            output_cost_per_million=1,
        )
        records = await runner.run([sample("budget", "ordinary")], "budget-run")
        assert records[0].success is False
        assert records[0].error_classification == "budget_exceeded"


def test_load_records_keeps_latest_checkpoint_for_a_sample(tmp_path: object) -> None:
    path = Path(tmp_path) / "records.jsonl"
    path.write_text(
        '{"run_id":"r","sample_id":"s","dataset":"d","model":"m",'
        '"provider":"p","prediction":null,"quality_score":null,"input_tokens":null,'
        '"output_tokens":null,"latency_ms":1,"estimated_cost_usd":0,"success":false,'
        '"error_classification":"server","created_at":"2026-01-01T00:00:00+00:00"}\n'
        '{"run_id":"r","sample_id":"s","dataset":"d","model":"m",'
        '"provider":"p","prediction":"ok","quality_score":1,"input_tokens":1,'
        '"output_tokens":1,"latency_ms":1,"estimated_cost_usd":0,"success":true,'
        '"error_classification":null,"created_at":"2026-01-01T00:00:01+00:00"}\n'
    )
    assert load_records(str(path))[0].success is True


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


def test_ml_ready_schema_is_validated_without_training() -> None:
    assert MLReadyObservation.model_fields["schema_version"].default == "phase4-observation-1"
