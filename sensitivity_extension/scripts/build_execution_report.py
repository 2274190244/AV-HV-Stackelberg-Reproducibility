#!/usr/bin/env python3
"""Build a fail-closed sensitivity execution and frozen-hash report."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_frozen_hash_line(line: str) -> tuple[str, int, str]:
    """Parse ``{sha256}  {size:>12}  {relative_path}`` without splitting path spaces."""

    if len(line) < 81 or line[64:66] != "  " or line[78:80] != "  ":
        raise ValueError("expected fixed-width SHA-256, size and relative path fields")
    expected, size_field, relative_path = line[:64], line[66:78], line[80:]
    if len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected):
        raise ValueError("invalid SHA-256 field")
    if not size_field.strip().isdigit():
        raise ValueError("invalid byte-size field")
    if not relative_path or Path(relative_path).is_absolute():
        raise ValueError("relative path is empty or absolute")
    return expected.lower(), int(size_field), relative_path


def audit_frozen_hashes(path: Path) -> tuple[list[dict], list[str]]:
    records, errors = [], []
    if not path.exists():
        return records, [f"missing frozen hash inventory: {path}"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, expected_size, relative_path = parse_frozen_hash_line(line)
        except ValueError as error:
            errors.append(f"line {line_number}: {error}")
            continue
        target = ROOT / relative_path
        exists = target.is_file()
        actual_size = target.stat().st_size if exists else None
        actual_hash = sha(target) if exists else None
        records.append({
            "relative_path": relative_path,
            "expected_size": expected_size,
            "actual_size": actual_size,
            "expected_sha256": expected,
            "actual_sha256": actual_hash,
            "ok": exists and actual_size == expected_size and actual_hash == expected,
        })
    if not records:
        errors.append("frozen hash inventory contains no valid records")
    return records, errors


def main() -> int:
    registry_path = ROOT / "config/sensitivity/sensitivity_registry.json"
    rows, errors = [], []
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        registry = {"variants": []}
        errors.append(f"unreadable registry: {error}")

    for variant in registry.get("variants", []):
        for seed in variant.get("execution_seeds", []):
            complete = ROOT / "data/sensitivity" / variant["variant_id"] / f"seed_{seed:04d}" / "complete.json"
            if not complete.exists():
                rows.append({"variant_id": variant["variant_id"], "seed": seed, "status": "MISSING",
                             "runs": 0, "simulated_runs": 0, "reused_runs": 0, "elapsed_seconds": None})
                continue
            try:
                metadata = json.loads(complete.read_text(encoding="utf-8"))
                rows.append({
                    "variant_id": variant["variant_id"], "seed": seed,
                    "status": metadata["status"], "runs": metadata["run_count"],
                    "simulated_runs": metadata["simulated_run_count"],
                    "reused_runs": metadata["reused_run_count"],
                    "elapsed_seconds": metadata["elapsed_seconds"],
                })
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
                errors.append(f"invalid completion metadata {complete.relative_to(ROOT)}: {error}")
                rows.append({"variant_id": variant["variant_id"], "seed": seed, "status": "INVALID",
                             "runs": 0, "simulated_runs": 0, "reused_runs": 0, "elapsed_seconds": None})

    frame = pd.DataFrame(rows, columns=[
        "variant_id", "seed", "status", "runs", "simulated_runs", "reused_runs", "elapsed_seconds"
    ])
    output = ROOT / "logs/sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "execution_status.csv", index=False)

    frozen, parse_errors = audit_frozen_hashes(ROOT / "metadata/baseline_frozen_hashes_before.txt")
    errors.extend(parse_errors)
    statuses_ok = len(frame) > 0 and bool((frame.status == "PASS").all())
    hashes_ok = len(frozen) > 0 and all(record["ok"] for record in frozen)
    overall_ok = statuses_ok and hashes_ok and not errors

    lines = [
        "# Sensitivity and Robustness Execution Report", "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}", "",
        f"Python: {platform.python_version()}", f"Platform: {platform.platform()}", "",
        f"Registered executions: {len(frame)}",
        f"Completed executions: {int((frame.status == 'PASS').sum()) if len(frame) else 0}",
        f"Archived run-level records: {int(frame.runs.sum()) if len(frame) else 0}",
        f"Actually simulated run-level records: {int(frame.simulated_runs.sum()) if len(frame) else 0}",
        f"Exactly reused run-level records: {int(frame.reused_runs.sum()) if len(frame) else 0}",
        f"Total execution seconds: {frame.elapsed_seconds.fillna(0).sum():.1f}" if len(frame) else "Total execution seconds: 0.0",
        "", f"Frozen baseline files unchanged: {sum(record['ok'] for record in frozen)}/{len(frozen)}", "",
        f"**OVERALL:** {'PASS' if overall_ok else 'FAIL'}", "", "## Execution status", "",
    ]
    lines.extend(
        f"- `{row.variant_id}` seed `{row.seed}`: **{row.status}**; archived {int(row.runs):,}, "
        f"simulated {int(row.simulated_runs):,}, reused {int(row.reused_runs):,}."
        for row in frame.itertuples()
    )
    lines.extend(["", "## Baseline hash audit", ""])
    lines.extend(f"- {'PASS' if record['ok'] else 'FAIL'} `{record['relative_path']}`" for record in frozen)
    if errors:
        lines.extend(["", "## Fail-closed errors", ""])
        lines.extend(f"- {error}" for error in errors)
    (output / "execution_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "execution_report.md")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
