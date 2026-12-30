"""Bounded local infrastructure load test; always targets the deterministic mock model."""

from locust import HttpUser, between, task


class InferPilotMockUser(HttpUser):
    wait_time = between(0.05, 0.15)

    @task(8)
    def chat(self) -> None:
        with self.client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-small",
                "messages": [{"role": "user", "content": "Load-test request."}],
                "constraints": {"max_output_tokens": 64},
            },
            name="chat/mock-small",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")

    @task(2)
    def route(self) -> None:
        self.client.post(
            "/v1/route",
            json={"messages": [{"role": "user", "content": "Route this request."}]},
            name="route",
        )

    @task(1)
    def cache_stats(self) -> None:
        self.client.get("/v1/cache/stats", name="cache/stats")
