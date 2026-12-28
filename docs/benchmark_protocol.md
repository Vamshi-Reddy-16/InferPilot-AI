# Phase 3 benchmark protocol

Every run must write a manifest containing the dataset commit, sample JSONL checksum, run seed, provider/model identifiers, concurrency, request limit, budget, and evaluation code version. Results are append-only JSONL records and can be converted to Parquet by downstream tooling when `pyarrow` is installed.

The batch runner requires an explicitly selected real provider and model. It never substitutes `MockProvider` for an unavailable live provider. Existing checkpoints are read by `sample_id`, so interrupted runs resume without reissuing completed prompts.

Report these strategy rows separately:

- `always-cheapest`
- `always-strongest`
- `rule-based`
- `retrospective-oracle` — a non-deployable upper-bound reference that may use observed outcomes.

Include successful and failed attempts in cost/latency accounting. Report coverage, failures, mean/median/p95 latency, total cost, cost per successful request, objective quality, and constraint violations. Do not publish a benchmark score when the run used only mocks or synthetic fixtures; label those measurements explicitly.

HumanEval code is executed only in a short-lived isolated subprocess with a timeout, isolated interpreter mode, minimal environment, and temporary working directory. This is a local safety boundary, not a hardened container or security sandbox; production code evaluation requires stronger isolation.
