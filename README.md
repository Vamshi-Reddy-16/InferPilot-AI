# InferPilot-AI

InferPilot-AI is a Phase 1 foundation for a research-oriented LLM inference gateway. It contains a deterministic routing baseline, provider abstraction, FastAPI API, and reproducible offline evaluation harness. It deliberately does not claim that mock output or synthetic scores represent real model performance.

## Architecture

```text
src/inferpilot/
  api.py                 FastAPI routes and consistent HTTP errors
  config.py              environment-backed settings
  logging.py             JSON structured logging
  models.py              Pydantic domain/API schemas
  routing.py             deterministic eligibility, ranking, and traces
  providers/             provider contract and offline mock provider
  evaluation/harness.py  synthetic fixture evaluation
tests/                   routing, API, and evaluation tests
```

The routing engine estimates input tokens, applies context/cost/latency/quality constraints, ranks eligible models according to a configurable policy, and returns ranked fallback candidates plus a trace. When no model qualifies, the response is explicit and the chat API returns HTTP 422.

## Installation and usage

Python 3.12 is supported. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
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

The initial chat endpoint operates only with explicitly local deterministic mock providers. Future Gemini, OpenAI-compatible, and Ollama adapters should implement `InferenceProvider` without changing routing or API contracts.

## Verification

```bash
ruff check .
ruff format --check .
mypy src
pytest -q
python -m inferpilot.evaluation.harness --json
```

The evaluation command uses synthetic fixtures and analytical model capability metadata. Its latency is routing-harness execution latency, not provider inference latency. No production benchmark, quality claim, credentials, or external service integration is included in Phase 1.

## Limitations and roadmap

Token estimation is a transparent character-based heuristic, not a tokenizer. Quality and latency are configured capability metadata, not measured observations. The mock provider is not a proxy for an actual LLM. There is no persistence, streaming, auth, rate limiting, retries, telemetry backend, or frontend.

Phase 2 can add measured provider adapters, tokenizer-aware accounting, calibration data, richer evaluation datasets, and operational controls once those choices and data sources are defined.
