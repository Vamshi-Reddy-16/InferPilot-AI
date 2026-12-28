# Phase 3 dataset cards and protocol

The Phase 3 manifest is implemented in `inferpilot.datasets.manifest`. It pins the current upstream repository commit, source URL, declared license, split/configuration, evaluation method, and redistribution note. The downloaded corpus is intentionally outside Git under `data/`.

| Dataset | Category | Pinned revision | Declared license | Evaluation |
|---|---|---|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Mathematical reasoning | `740312add88f781978c0658806c59bc2815b9866` | MIT | Numeric final answer |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Knowledge/reasoning | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | Multiple-choice accuracy |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | Code generation | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | MIT | Isolated execution |
| [IFEval](https://huggingface.co/datasets/google/IFEval) | Instruction following | `966cd89545d6b6acfd7638bc708b98261ca58e84` | Apache-2.0 | Verifiable instruction checks |

The source cards declare these licenses; users remain responsible for preserving notices and checking any upstream terms beyond the dataset card. Dataset contents are not committed to this repository.

## Acquisition

```bash
conda activate inferpilot
conda run -n inferpilot pip install ".[dev,evaluation]"
python -m inferpilot.datasets.cli manifest --output data/manifest.json
python -m inferpilot.datasets.cli download gsm8k --cache-dir data/cache --output-dir data/normalized/gsm8k
python -m inferpilot.datasets.cli download mmlu --cache-dir data/cache --output-dir data/normalized/mmlu
python -m inferpilot.datasets.cli download humaneval --cache-dir data/cache --output-dir data/normalized/humaneval
python -m inferpilot.datasets.cli download ifeval --cache-dir data/cache --output-dir data/normalized/ifeval
```

Each download writes normalized JSONL plus a report containing the deterministic seed, duplicate IDs, and SHA-256 checksums. The pipeline groups by `prompt_family` before assigning train/validation/test partitions; it does not split related prompts across partitions. For benchmark-only use, prefer the source test split and keep it separate from development data.
