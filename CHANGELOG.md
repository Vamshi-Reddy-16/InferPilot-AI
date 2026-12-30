# Changelog

## 1.0.0-rc.2 — 2026-12-30

- Fixed authenticated admin API-key creation to accept JSON request bodies.
- Propagated sanitized SSE provider errors to the Studio playground instead of
  rendering an empty assistant response.
- Added authenticated desktop/mobile Playwright coverage and configurable local
  Vite API proxy targets.

## 1.0.0-rc.1 — 2026-12-30

Release candidate for the evidence-backed InferPilot gateway.

- Added reproducible Phase 10 offline routing replay over 200 valid live Gemini
  observations, including exact paired-prompt accounting.
- Corrected ML preprocessing so vectorizers are fit only on the grouped training
  partition; added statistical baseline metrics and token/cost provenance.
- Verified artifact loading, adaptive routing traces, deterministic fallback, API
  security controls, frontend smoke tests, and PostgreSQL/Redis hosted CI probes.
- Documented real limitations: weak complexity labels, small Gemini-only corpus,
  unavailable local Docker, and blocked live-cache validation due network access.

This is not a stable production release. See `docs/phase10_report.md` for
methodology, measurements, and threats to validity.
