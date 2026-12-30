# Phase 10 final validation report

Date: 2026-12-30. This report is reproducible from ignored local benchmark
records and contains no prompts, responses, credentials, or model binaries.

## Dataset and reproducibility

The canonical loader consumes the corrected aggregate, two Phase 9 smoke record
files, and all Phase 9B JSONL files, then deduplicates by sample, model, and
provider. It found 218 input records, 200 valid unique observations, 15 failed
provider records, and 2 missing-quality/evaluator records. The fingerprint after
adding token provenance fields is
`0f034b1bfd23cc670545507a46b96887af2efe5715726d9f9a957ba16ce5ef8a`.

There are 110 prompt families: 90 complete two-model pairs (180 observations)
and 20 incomplete families excluded from paired policy scoring. The grouped
held-out split contains 147 training observations, 53 held-out observations,
and 25 complete held-out pairs. No held-out response quality or latency is used
as a deployable routing feature.

Run the replay with:

```bash
conda run -n inferpilot python scripts/phase10_validation.py
```

It writes ignored JSON, CSV, and Markdown reports under
`data/results/phase10-final/`.

## ML artifact audit

Preprocessing is fit only on the training partition. Complexity labels are weak
supervision derived from dataset metadata, prompt length, and task structure;
they are not human-annotated ground truth.

| Metric | Learned result | Simple baseline |
|---|---:|---:|
| Complexity accuracy | 0.8868 logistic / 0.9623 gradient | 0.7358 majority |
| Complexity weighted F1 | 0.8856 | not applicable |
| Quality MAE | 0.2764 | 0.2660 mean predictor |
| Quality RMSE | 0.4113 | not recorded |
| Latency MAE | 2,975.18 ms random forest | 3,184.98 ms mean predictor |
| Latency ridge MAE | 3,266.91 ms | 3,184.98 ms mean predictor |

The quality model does not beat the mean baseline on this corpus, so no quality
prediction improvement is claimed. The latency forest is modestly better than
the mean baseline, with substantial residual uncertainty.

`data/models/phase10/models.joblib` loaded successfully after a fresh Python
process. With `INFERPILOT_ENABLE_LEARNED_ROUTING=true`,
`INFERPILOT_LEARNED_ARTIFACT_PATH=data/models/phase10/models.joblib`, and
`INFERPILOT_ROUTING_MODE=adaptive`, the gateway returned an adaptive routing
trace and valid learned estimates. Missing, malformed, or out-of-range artifacts
continue to fall back safely.

## Routing-policy replay

This is offline replay of real Gemini outcomes, not newly executed routing. All
policies covered the 25 held-out complete pairs. Both observed models had the
same reported Free-tier cost, and training-side statistics selected the same
model for every deployable policy in this split.

| Policy | Quality | Mean latency | Median | P95 | Coverage | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Always-cheapest | 0.7467 | 3777.24 ms | 1156.49 ms | 14442.94 ms | 1.000 | $0 |
| Always-strongest | 0.7467 | 3777.24 ms | 1156.49 ms | 14442.94 ms | 1.000 | $0 |
| Rule-based | 0.7467 | 3777.24 ms | 1156.49 ms | 14442.94 ms | 1.000 | $0 |
| Adaptive statistical | 0.7467 | 3777.24 ms | 1156.49 ms | 14442.94 ms | 1.000 | $0 |
| Learned | 0.7467 | 3777.24 ms | 1156.49 ms | 14442.94 ms | 1.000 | $0 |
| Retrospective oracle | 0.8067 | 1945.81 ms | 1094.89 ms | 6580.86 ms | 1.000 | $0 |

The oracle is non-deployable because it selects using held-out actual quality.
Routing overhead and constraint violations were not measurable in replay.
Selected held-out outcomes for deployable policies totaled 1,600 input and
4,757 output tokens; reported Free-tier cost was `$0.00`.

## Cache and context validation

Adversarial semantic-cache tests cover changed numbers, dates, negation, and
opposing instructions. Exact-cache, TTL, isolation, and context-preservation
unit tests pass. A live exact-cache probe was attempted with a strict `$0`
gateway budget, but the environment could not resolve
`generativelanguage.googleapis.com`; both attempts returned 503, no response
was cached, and no API charge occurred. Therefore no live cache hit-rate,
quality-preservation, or avoided-cost claim is made. Sentence-transformer
weights were not downloaded.

## Infrastructure, security, and frontend

Hosted GitHub Actions run `52678557170` passed backend verification, frontend
build/tests, and PostgreSQL 16 / Redis 7 service probes. Docker is unavailable
locally, so this does not claim local Compose persistence or restart testing.
The local mock-provider load test remains infrastructure-only: 369 requests,
0 failures, 36.81 requests/s, median 7 ms, approximate p95 13 ms.

The security audit confirmed ignored/untracked `.env`, salted API-key storage,
revocation, tenant-scoped telemetry/cache scope, protected admin operations,
security headers, redacted telemetry, and no secret-scan findings. InferPilot
Studio passed its Chromium smoke test against the local API, including
navigation, mock SSE, screenshot capture, and theme switching. The genuine
screenshot is `frontend/test-results/studio-overview.png` locally.

## Threats to validity

The corpus is small, Gemini-only, Free-tier sampled, and contains weak labels.
The held-out pairs are not representative of a production workload. No learned
routing improvement, paid-cost projection, semantic-cache quality claim, or
real-provider throughput claim should be inferred from this report.
