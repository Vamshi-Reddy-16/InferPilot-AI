from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inferpilot.api import create_app

client = TestClient(create_app())


def test_health_and_models() -> None:
    assert client.get("/health").status_code == 200
    response = client.get("/v1/models")
    assert response.status_code == 200
    model_ids = {item["model_id"] for item in response.json()}
    assert {"mock-small", "mock-large"}.issubset(model_ids)


def test_route_and_mock_chat() -> None:
    payload = {"messages": [{"role": "user", "content": "Hello"}]}
    route = client.post("/v1/route", json=payload)
    assert route.status_code == 200
    assert route.json()["selected_model"] == "mock-small"
    chat = client.post("/v1/chat/completions", json=payload)
    assert chat.status_code == 200
    assert chat.json()["mock_response"] is True


def test_request_explorer_returns_sanitized_rows() -> None:
    payload = {"messages": [{"role": "user", "content": "Explorer smoke test"}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 200
    response = client.get("/v1/requests?limit=10&offset=0")
    assert response.status_code == 200
    rows = response.json()
    assert rows
    assert "request_id" in rows[0]
    assert "content" not in rows[0]


def test_validation_error() -> None:
    response = client.post("/v1/route", json={"messages": []})
    assert response.status_code == 422


def test_cache_stats_and_protected_invalidation() -> None:
    assert client.get("/v1/cache/stats").status_code == 200
    assert client.delete("/v1/cache").status_code == 403
    assert client.get("/metrics").status_code == 200


def test_phase9_telemetry_reports_and_ml_status_endpoints() -> None:
    summary = client.get("/v1/metrics/summary")
    assert summary.status_code == 200
    assert {"p50_latency_ms", "p95_latency_ms", "p99_latency_ms"}.issubset(summary.json())
    assert client.get("/v1/metrics/timeseries").status_code == 200
    assert client.get("/v1/benchmarks/reports").status_code == 200
    assert client.get("/v1/ml/status").status_code == 200
    assert client.get("/health").headers["X-Content-Type-Options"] == "nosniff"


def test_admin_key_creation_accepts_json_body(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from inferpilot.config import get_settings

    monkeypatch.setenv("INFERPILOT_API_ADMIN_BOOTSTRAP_TOKEN", "test-admin")
    monkeypatch.setenv("INFERPILOT_API_KEY_STORE_PATH", str(tmp_path / "keys.db"))
    get_settings.cache_clear()
    try:
        response = TestClient(create_app()).post(
            "/v1/admin/keys",
            headers={"X-Admin-Token": "test-admin"},
            json={"tenant_id": "tenant-a", "role": "developer"},
        )
        assert response.status_code == 200
        assert response.json()["api_key"].startswith("ipk_")
    finally:
        get_settings.cache_clear()
