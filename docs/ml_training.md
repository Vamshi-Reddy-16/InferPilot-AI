# Phase 4 training record

The current real training run is reproducible from the ignored local benchmark
records and normalized dataset directories. The loader deduplicates by
`sample_id`, model, and provider, excludes unsuccessful calls and missing
quality/latency labels, and writes a dataset fingerprint before training.

The observed corpus used 200 valid unique observations, excluding 15 provider
failures and 2 evaluator/missing-label records. Complexity labels are weak
supervision derived from dataset metadata, token length, and task structure;
they are not human annotations. The split is grouped by prompt family to keep
paired or near-duplicate prompts out of the held-out evaluation set.

The saved local artifacts are:

```text
data/models/phase9b/models.joblib
data/models/phase9b/metrics.json
data/models/phase9b/dataset_manifest.json
data/models/phase9b/training_manifest.json
```

The 147/53 held-out run produced:

- complexity logistic accuracy 0.8868, weighted F1 0.8856;
- complexity gradient accuracy 0.9245;
- quality MAE 0.2767 and RMSE 0.4135;
- latency random-forest MAE 2,945.96 ms (ridge MAE 3,249.43 ms).

These metrics are descriptive of this small, weakly labelled, Gemini-only
corpus. They do not establish generalization or routing improvement. The
runtime keeps deterministic routing as the safe fallback when artifacts are
absent, invalid, or produce out-of-range predictions.
