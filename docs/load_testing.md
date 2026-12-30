# InferPilot local load testing

The repository includes `loadtest/locustfile.py`. It targets `mock-small` explicitly, so its measurements are infrastructure measurements and never real LLM throughput.

```bash
conda activate inferpilot
uvicorn inferpilot.main:app --host 127.0.0.1 --port 8000
conda run -n inferpilot locust -f loadtest/locustfile.py --headless \
  -u 4 -r 4 -t 10s --host http://127.0.0.1:8000 --only-summary
```

Observed on the development MacBook Air during Phase 9B: 4 users, 10 seconds, 369 requests, zero failures with the request limiter explicitly raised to 10,000 requests/minute; aggregate median latency was 7 ms, approximate p95 was 13 ms, and peak reported throughput was 36.81 requests/second. Chat/mock-small produced 259 requests with median 9 ms and approximate p95 15 ms. A separate run with the default 120 requests/minute limiter produced 367 requests and 222 HTTP 429 failures, confirming rate-limit enforcement. These results exclude provider inference and should not be presented as model latency or capacity.
