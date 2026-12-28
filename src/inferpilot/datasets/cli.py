"""Dataset pipeline command line interface."""

import argparse
import json
from pathlib import Path

from inferpilot.datasets.manifest import DATASETS, write_manifest
from inferpilot.datasets.pipeline import load_huggingface, validate_and_write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--output", default="data/manifest.json")
    download = sub.add_parser("download")
    download.add_argument("dataset", choices=[spec.key for spec in DATASETS])
    download.add_argument("--cache-dir", default="data/cache")
    download.add_argument("--output-dir", default="data/normalized")
    download.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    if args.command == "manifest":
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        write_manifest(args.output)
        print(args.output)
    else:
        report = validate_and_write(
            load_huggingface(args.dataset, args.cache_dir), args.output_dir, args.seed
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
