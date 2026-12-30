import json

from inferpilot.ml_dataset import load_observations


def test_ml_dataset_deduplicates_and_excludes_invalid_records(tmp_path: object) -> None:
    root = tmp_path
    sample_dir = root / "samples"
    sample_dir.mkdir()
    (sample_dir / "test.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "prompt": "What is 2 + 2?",
                "prompt_family": "family-1",
                "task_category": "mathematical_reasoning",
                "input_tokens": 5,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = root / "records.jsonl"
    records.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "model": "m",
                "provider": "p",
                "success": True,
                "quality_score": 1,
                "latency_ms": 10,
                "input_tokens": 5,
                "output_tokens": 7,
                "estimated_cost_usd": 0,
            }
        )
        + "\n"
        + json.dumps({"sample_id": "s1", "model": "m", "provider": "p", "success": False})
        + "\n",
        encoding="utf-8",
    )
    rows, manifest = load_observations([str(records)], [str(sample_dir)])
    assert len(rows) == 1
    assert manifest["valid_unique_observations"] == 1
    assert manifest["excluded"]["failed"] == 1
    assert rows[0].input_tokens == 5
    assert rows[0].output_tokens == 7
    assert rows[0].estimated_cost_usd == 0
