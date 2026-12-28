# InferPilot-AI Phase 2 architecture

```text
HTTP request
    -> Pydantic validation
    -> RoutingEngine (deterministic eligibility/ranking/trace)
    -> InferenceGateway (deadline, budget, retry, fallback)
    -> InferenceProvider adapter
       ├── MockProvider (offline)
       ├── OpenAIProvider (official AsyncOpenAI SDK)
       ├── GeminiProvider (official google-genai async surface)
       └── OllamaProvider (official HTTP API)
    -> normalized response + SQLite telemetry
```

Providers expose a common async contract. Provider errors are normalized into authentication, rate-limit, timeout, server, provider, and fallback-exhausted classes. Only transient failures are retried, and all retries share the request deadline. A failed eligible model can fall through to the next ranked candidate.

The model registry distinguishes `healthy`, `unavailable`, `unconfigured`, and `unknown`. Discovery is provider-specific and is never replaced with a hardcoded availability claim. Pricing, quality, and measured latency remain unavailable unless supplied by provider metadata or explicit `INFERPILOT_PRICING_JSON` configuration.

SQLite stores request and attempt metadata only: IDs, provider/model, routing outcome, token usage, latencies, cost, errors, and fallback reasons. Prompts and responses are intentionally excluded.
