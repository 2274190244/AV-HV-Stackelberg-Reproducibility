from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.config import load_config
from av_hv_sim.validation import validate_database_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the AV-HV CSV database.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-scenarios", type=int)
    parser.add_argument("--expected-runs", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = validate_database_directory(
        args.data,
        config,
        expected_scenarios=args.expected_scenarios,
        expected_runs=args.expected_runs,
    )
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

