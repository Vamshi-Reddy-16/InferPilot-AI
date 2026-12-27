from inferpilot.evaluation.harness import evaluate


def test_evaluation_has_expected_matrix_and_rejection() -> None:
    rows = evaluate()
    assert len(rows) == 9
    assert any(row.rejected for row in rows)
    assert all(row.routing_latency_ms >= 0 for row in rows)
