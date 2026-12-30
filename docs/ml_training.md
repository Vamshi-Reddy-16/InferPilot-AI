# Phase 4 training record

The current real training run is reproducible from the ignored local benchmark
records and normalized dataset directories. The loader deduplicates by
`sample_id`, model, and provider, excludes unsuccessful calls and missing
quality/latency labels, and writes a dataset fingerprint before training.

Rebuild the artifact without committing local benchmark data:

```bash
conda run -n inferpilot python scripts/train_phase10.py
```

The observed corpus used 200 valid unique observations, excluding 15 provider
failures and 2 evaluator/missing-label records. Complexity labels are weak
supervision derived from dataset metadata, token length, and task structure;
they are not human annotations. The split is grouped by prompt family to keep
paired or near-duplicate prompts out of the held-out evaluation set.

The saved local artifacts are:

```text
data/models/phase10/models.joblib
data/models/phase10/metrics.json
data/models/phase10/dataset_manifest.json
data/models/phase10/training_manifest.json
```

The 147/53 held-out run produced:

- complexity logistic accuracy 0.8868, weighted F1 0.8856;
- complexity gradient accuracy 0.9623 (majority baseline 0.7358);
- quality MAE 0.2764 and RMSE 0.4113 (mean baseline MAE 0.2660);
- latency random-forest MAE 2,975.18 ms (mean baseline 3,184.98 ms; ridge 3,266.91 ms).

These metrics are descriptive of this small, weakly labelled, Gemini-only
corpus. They do not establish generalization or routing improvement. The
runtime keeps deterministic routing as the safe fallback when artifacts are
absent, invalid, or produce out-of-range predictions.
