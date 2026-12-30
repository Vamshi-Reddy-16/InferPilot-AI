# InferPilot-AI

InferPilot-AI is a research-oriented, production-minded LLM inference gateway. Phase 2 adds asynchronous Gemini, OpenAI-compatible, and Ollama adapters, dynamic availability discovery, bounded retries/fallbacks, and sanitized SQLite telemetry. Live providers remain opt-in; mock output and synthetic scores are never presented as real model performance.

## Architecture

```text
src/inferpilot/
  api.py                 FastAPI routes and consistent HTTP errors
  config.py              environment-backed settings
  logging.py             JSON structured logging
  models.py              Pydantic domain/API schemas
  routing.py             deterministic eligibility, ranking, and traces
  registry.py            provider/model discovery and explicit status
  gateway.py             deadlines, budgets, retries, and fallback execution
  telemetry.py           sanitized SQLite request/attempt measurements
  providers/             async SDK/HTTP adapters and offline mock provider
frontend/                 InferPilot Studio React/TypeScript control plane
  evaluation/harness.py  synthetic fixture evaluation
tests/                   routing, API, and evaluation tests
```

The routing engine estimates input tokens, applies context/cost/latency/quality constraints, ranks eligible models according to a configurable policy, and returns ranked fallback candidates plus a trace. When no model qualifies, the response is explicit and the chat API returns HTTP 422.

## Installation and usage

Python 3.12 is required. The verified local environment is the `inferpilot` Conda environment:

```bash
conda activate inferpilot
pip install ".[dev]"
cp .env.example .env
uvicorn inferpilot.main:app --reload
```

Then visit `/docs`, or try:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
curl -X POST http://127.0.0.1:8000/v1/route -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Explain routing."}]}'
```

The chat endpoint uses real providers only when credentials/model configuration is present. Configure `INFERPILOT_OPENAI_API_KEY` plus `INFERPILOT_OPENAI_MODELS`, `INFERPILOT_GEMINI_API_KEY` plus `INFERPILOT_GEMINI_MODELS`, or `INFERPILOT_OLLAMA_MODELS` for a local Ollama instance. Provider SDKs use their current async APIs; model discovery is performed by `/v1/providers` for configured providers.

Phase 2 endpoints include:

- `GET /v1/providers` — configured, unavailable, healthy, or unconfigured status.
- `GET /v1/models` — registered capability and pricing metadata.
- `GET /v1/metrics/summary` — aggregate SQLite measurements.
- `GET /v1/requests?limit=50&offset=0` — tenant-scoped sanitized request history.
- `GET /v1/requests/{request_id}` — sanitized execution attempts and fallback trace.

Intentional OpenAI compatibility deviation: routing controls (`policy`, `constraints`) are accepted, responses always include the provider and `mock_response` marker, and streaming is available through SSE but does not support fallback after partial output. Raw prompts and responses are not stored by default.

Pricing metadata is never inferred. Supply it explicitly with `INFERPILOT_PRICING_JSON`, for example:

```json
{"your-model":{"input_cost_per_million":1.0,"output_cost_per_million":2.0,"source":"provider pricing page","effective_date":"2026-12-28"}}
```

## Verification

```bash
conda run -n inferpilot ruff check .
conda run -n inferpilot ruff format --check .
conda run -n inferpilot python -m mypy src
conda run -n inferpilot python -m pytest -q
python -m inferpilot.evaluation.harness --json
conda run -n inferpilot python -m inferpilot.benchmark providers
```

The existing evaluation command uses synthetic fixtures and analytical model capability metadata. Its latency is routing-harness execution latency, not provider inference latency. Phase 3's dataset and batch commands are reproducible but require the optional evaluation dependencies and explicit live-provider configuration for real model measurements.

## Limitations and roadmap

Token estimation is a transparent character-based heuristic, not a tokenizer. Quality, latency, context, and pricing are unavailable until supplied by discovery/configuration; no values are fabricated. Provider time-to-first-token is unavailable for non-streaming calls. The mock provider is not a proxy for an actual LLM. API-key authentication is opt-in and persisted as salted hashes; SQLite remains local and single-process oriented unless PostgreSQL/Redis deployment is enabled.

Phase 3 provides pinned dataset acquisition, objective evaluators, resumable batch inference, streaming SSE, and benchmark aggregation. Phase 4 training and Phase 5 adaptive routing are implemented behind explicit commands and configuration, but their evidence remains limited as documented below.

Phase 3B adds the end-to-end real-provider benchmark command. First normalize a pinned dataset, then run a controlled split:

```bash
conda run -n inferpilot python -m inferpilot.datasets.cli download gsm8k \
  --cache-dir data/cache --output-dir data/normalized/gsm8k
conda run -n inferpilot python -m inferpilot.benchmark run \
  --dataset gsm8k --samples data/normalized/gsm8k --split test \
  --limit 10 --concurrency 2 --budget-usd 1.00 --output data/results/gsm8k
```

For a project confirmed to be on Gemini's Free tier, add `--free-tier --budget-usd 0` and keep the default six-second request pacing. The runner records free-tier cost as `$0`, checkpoints each sample, and stops on provider quota exhaustion.

Use `--download` on the benchmark command to combine pinned acquisition and normalization. The command refuses to run when no configured real provider is healthy, and never treats mock responses as empirical measurements. Reports contain `report.json`, `records.csv`, `report.md`, per-model manifests, sample IDs, checksums, provider/model identifiers, generation parameters, pricing metadata, seed, Git commit, successful input/output token totals, and latency percentiles. The controlled live pilot is documented in `PROGRESS.md`; its local aggregate report is intentionally ignored because it contains generated benchmark observations.

Phase 4 training infrastructure is available behind an explicit command/configuration path, including TF-IDF and lexical baselines, learned quality/latency estimators, artifact fingerprints, held-out group splits, and safe deterministic-routing fallback. A current local run has 200 valid unique observations and produces versioned ignored artifacts under `data/models/phase10/`; see [the training record](docs/ml_training.md) and [the Phase 10 report](docs/phase10_report.md). Labels are weak supervision and the metrics are not a production generalization claim.

Phase 5 adaptive routing can be enabled with `INFERPILOT_ROUTING_MODE=adaptive`. It enforces hard cost, latency, quality, context, and runtime-health constraints; selects among Pareto-optimal candidates using configurable cost/quality/latency/uncertainty weights; emits confidence and escalation traces; and keeps deterministic routing as the safe fallback when learned artifacts are unavailable or invalid. The Phase 10 offline replay used 25 held-out real pairs: all deployable policies selected the same model, so no routing improvement claim is made.

Phase 6 caching and context optimization are disabled by default. Enable exact caching with `INFERPILOT_ENABLE_EXACT_CACHE=true`; configure `INFERPILOT_CACHE_TTL_SECONDS`, `INFERPILOT_CACHE_CAPACITY`, and `INFERPILOT_CACHE_BACKEND=memory|redis`. Cache fingerprints isolate prompt, model/provider, generation settings, and `cache_scope`; `/v1/cache/stats` exposes hit/miss/eviction metrics, while `DELETE /v1/cache` requires `X-Cache-Admin-Token`. Semantic caching additionally requires `pip install '.[cache]'`, a sentence-transformer model, an explicit threshold, matching task/model/scope, and a quality floor. It never reuses an entry when those isolation checks fail.

Set `INFERPILOT_ENABLE_CONTEXT_OPTIMIZATION=true` to enable explicit duplicate-history removal and optional opt-in compression. System messages are preserved and every response includes `context_optimization` metadata with original, final, and removed token estimates. No real cache performance claim is made until cold/warm measurements are collected against live providers.

## InferPilot Studio

The `frontend/` workspace is a responsive React + TypeScript + Vite control plane. Start the API and Studio in separate terminals:

```bash
conda run -n inferpilot uvicorn inferpilot.main:app --reload
cd frontend && npm ci && npm run dev
```

Open `http://127.0.0.1:5173`. The Studio provides Overview, Inference Playground (SSE), Routing Intelligence, Model Registry, Benchmark & ML Lab, Cache Intelligence, Request Explorer, and Settings views. It uses the existing API endpoints and labels unavailable benchmark/ML fields as unavailable; it does not bundle provider credentials or persist admin tokens in browser storage. Vite proxies `/health`, `/v1`, and `/metrics` to the local API. The Request Explorer endpoint is tenant-scoped and returns sanitized telemetry only.

Frontend verification:

```bash
cd frontend
npm test
npm run build
npm run e2e
```

The browser smoke test verifies navigation and shell accessibility. Full live-provider cache measurements and local PostgreSQL/Redis deployment verification remain limitations documented in `PROGRESS.md`; hosted CI connectivity probes are not full application integration tests.

Phase 9 adds tenant-filtered latency percentiles and time-series telemetry at `/v1/metrics/summary` and `/v1/metrics/timeseries`, report discovery at `/v1/benchmarks/reports`, ML artifact status at `/v1/ml/status`, persisted API-key records, and optional OpenTelemetry spans that record only sanitized request metadata. Phase 10 adds a reproducible offline routing replay over 90 complete paired prompt families and 25 held-out pairs. See [the final validation report](docs/phase10_report.md) for measured results and limitations.

For multi-window benchmark collection, pass prior successful `records.jsonl` files with repeated `--exclude-records` options. The runner excludes their successful sample IDs before deterministic selection, while failed attempts remain eligible for retry. Phase 4 complexity labels use a documented weak-label protocol based on dataset difficulty metadata, token length, and task-specific structural features; these labels are explicitly proxies, not human ground truth.

Phase 7 production mode is optional. Set `INFERPILOT_API_AUTH_REQUIRED=true` and provide `INFERPILOT_API_ADMIN_BOOTSTRAP_TOKEN` to protect the API; API keys are salted PBKDF2 hashes, tenant-scoped, role-limited, revocable, and audited. `INFERPILOT_REQUESTS_PER_MINUTE` applies per tenant, while `INFERPILOT_MAX_CONCURRENT_REQUESTS` bounds in-flight work. Provider failures use closed/open/half-open circuit breakers. `/metrics` exposes Prometheus-compatible counters and latency summaries without prompts, responses, or secrets.

`docker compose up --build` provisions optional API, PostgreSQL, Redis, Prometheus, and Grafana services with health checks and persistent volumes. The default local process still uses SQLite and in-memory controls. Docker/Compose verification depends on Docker being installed; no Docker daemon is required for the Python test suite. Hosted CI currently proves only that PostgreSQL and Redis accept a connection and a basic probe query/ping inside service containers; it does not prove full application persistence, migrations, restart recovery, or multi-worker behavior.

The verified `inferpilot` environment also includes the `infrastructure` extra (Redis, psycopg, SQLAlchemy, Alembic) and `loadtest` extra (Locust). Docker is not installed on the current machine, so Compose and service persistence are not claimed as locally verified. Sentence-transformer dependencies and weights remain optional and were not downloaded without authorization for a substantial model download.

## Reproducibility and evidence

External users can regenerate the sanitized benchmark manifest, ML artifact, and offline routing report from their own licensed local records:

```bash
conda activate inferpilot
python scripts/train_phase10.py
python scripts/phase10_validation.py
```

The commands require the pinned normalized datasets and local benchmark records; they make no provider calls. The tracked [reproducibility manifest](reports/phase10/reproducibility_manifest.json) and [aggregate routing evidence](reports/phase10/routing_summary.csv) contain metadata and aggregate metrics only. Raw prompts, responses, credentials, and ignored model artifacts are intentionally excluded.

## InferPilot Studio screenshot

The screenshot is a genuine Chromium capture of the local Studio shell. It contains no credentials or private prompts; unavailable backend values remain visibly labelled as unavailable.

![InferPilot Studio overview](docs/screenshots/studio-overview.png)
