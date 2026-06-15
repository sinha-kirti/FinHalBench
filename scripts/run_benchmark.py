"""Run the FinHalBench benchmark suite.

Examples:
    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --dataset experiments/sample_benchmark.json --output-dir experiments/runs/sample
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finhalb.src.benchmark.runner import run_benchmark
from finhalb.src.models.adapters import available_families


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a FinHalBench benchmark")
    parser.add_argument("--dataset", type=str, default=None, help="Path to a benchmark dataset JSON file")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for benchmark outputs")
    parser.add_argument("--top-k", type=int, default=3, help="Number of contexts to retrieve")
    parser.add_argument("--model-family", type=str, default="chatgpt", choices=available_families(), help="Single family to run")
    parser.add_argument("--temperature", type=float, default=0.2, help="Adapter temperature for local family variants")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_benchmark(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
        model_family=args.model_family,
        temperature=args.temperature,
    )
    print(json.dumps(result["summary"], indent=2))
    print(f"Outputs written to: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
