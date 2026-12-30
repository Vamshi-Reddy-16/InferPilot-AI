"""Rebuild the ignored Phase 10 ML artifact from the canonical local corpus."""

import json
from pathlib import Path

from inferpilot.ml import train
from inferpilot.ml_dataset import load_observations


def main() -> None:
    records = [
        "data/results/expansion-v1-corrected/aggregate/records.csv",
        "data/results/phase9-smoke/gemini-gemini-3.1-flash-lite/records.jsonl",
        "data/results/phase9-smoke/gemini-gemini-3.5-flash-lite/records.jsonl",
    ]
    records.extend(
        str(path) for path in sorted(Path("data/results").glob("phase9b*/**/records.jsonl"))
    )
    rows, manifest = load_observations(
        records,
        ["data/normalized/gsm8k", "data/normalized/mmlu", "data/normalized/ifeval"],
    )
    metrics = train(rows, "data/models/phase10")
    print(json.dumps({"manifest": manifest, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
