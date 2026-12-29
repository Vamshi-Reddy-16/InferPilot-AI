# Phase 3 benchmark protocol

Every run must write a manifest containing the dataset commit, sample JSONL checksum, run seed, provider/model identifiers, concurrency, request limit, budget, and evaluation code version. Results are append-only JSONL records and can be converted to Parquet by downstream tooling when `pyarrow` is installed.

The batch runner requires an explicitly selected real provider and model. It never substitutes `MockProvider` for an unavailable live provider. Existing checkpoints are read by `sample_id`, so interrupted runs resume without reissuing completed prompts.

Report these strategy rows separately:

- `always-cheapest`
- `always-strongest`
- `rule-based`
- `retrospective-oracle` — a non-deployable upper-bound reference that may use observed outcomes.

The Phase 3B command is `python -m inferpilot.benchmark run`. It accepts a normalized JSONL file or directory, an explicit split, repeated `--sample-id` selectors, a seeded `--limit`, bounded `--concurrency`, `--max-requests`, and `--budget-usd`. It writes JSON, CSV, and Markdown reports. Provider availability is checked before execution; unconfigured or unavailable providers are skipped and are reported in the command output.

Each successful inference is evaluated immediately with the sample's declared evaluator. A score of zero is an incorrect answer. Evaluator exceptions are recorded separately as `evaluator_error_classification` and are not silently converted into incorrect answers. HumanEval retains the isolated subprocess boundary.

The report provenance includes the pinned dataset revision, normalized-file and selected-sample checksums, ordered sample IDs, evaluation schema version, Git commit, provider/model, generation parameters, pricing metadata, seed, and timestamps. `evaluation/ml_schema.py` defines the validated observation contract for Phase 4 quality and latency prediction; it does not train a model.

Include successful and failed attempts in cost/latency accounting. Report coverage, failures, mean/median/p95 latency, total cost, cost per successful request, objective quality, and constraint violations. Do not publish a benchmark score when the run used only mocks or synthetic fixtures; label those measurements explicitly.

HumanEval code is executed only in a short-lived isolated subprocess with a timeout, isolated interpreter mode, minimal environment, and temporary working directory. This is a local safety boundary, not a hardened container or security sandbox; production code evaluation requires stronger isolation.
