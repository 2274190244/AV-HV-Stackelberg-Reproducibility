#!/usr/bin/env python3
"""Export one selected run and its decisions/beliefs without hard-coded paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.serialization import read_csv_auto


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def resolve_table(directory: Path, stem: str) -> Path:
    matches = [directory / f"{stem}.csv{suffix}" for suffix in ("", ".gz", ".xz")]
    existing = [path for path in matches if path.is_file()]
    if len(existing) != 1:
        raise FileNotFoundError(f"expected one {stem} table in {directory}; found {existing}")
    return existing[0]


def main() -> int:
    args = parse_args()
    execution_dir = args.execution_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for stem in ("game_instances", "decisions", "beliefs_bu"):
        table = read_csv_auto(resolve_table(execution_dir, stem), low_memory=False)
        selected = table[table.run_id.astype(str) == args.run_id]
        if stem == "game_instances" and len(selected) != 1:
            raise ValueError(f"run_id must identify exactly one game row; got {len(selected)}")
        path = output_dir / f"selected_{stem}.csv"
        selected.to_csv(path, index=False)
        outputs[stem] = {"path": path.name, "rows": len(selected)}
    complete_path = execution_dir / "complete.json"
    metadata = json.loads(complete_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "PASS":
        raise ValueError("selected case source execution is not PASS")
    source_identity = {
        "variant_id": metadata["variant_id"],
        "execution_seed": int(metadata["execution_seed"]),
        "complete_json_sha256": hashlib.sha256(complete_path.read_bytes()).hexdigest(),
    }
    (output_dir / "selected_case.json").write_text(
        json.dumps({
            "run_id": args.run_id,
            "selection_rule": "BU run sorted by prediction_error_any desc, update_opportunities desc, run_id asc",
            "source": source_identity,
            "outputs": outputs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
