#!/usr/bin/env python3
"""Freeze the sensitivity payload manifest without self-reference."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "metadata/sensitivity_manifest.json"
PAYLOAD_ROOTS = (
    "config/sensitivity", "data/sensitivity", "analysis/sensitivity", "logs/sensitivity",
    "docs", "notebooks/03_sensitivity_workflow.ipynb", "src/av_hv_sim/robustness.py",
    "src/av_hv_sim/sensitivity.py", "src/av_hv_sim/sensitivity_analysis.py", "scripts",
    "tests/test_sensitivity.py", "metadata/baseline_frozen_hashes_before.txt",
)
MANIFEST_NAMES = {
    "analysis_manifest.json", "manifest.json", "submission_manifest.json",
    "sensitivity_manifest.json", "final_manifest.json", "final_manifest.csv",
    "final_manifest_xz.json", "final_manifest_xz.csv", "split_manifest.json",
}
CACHE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def include_payload(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if path == OUTPUT or path.name in MANIFEST_NAMES:
        return False
    if any(part in CACHE_PARTS for part in relative.parts):
        return False
    if path.suffix.lower() in {".pyc", ".pyo", ".zip"}:
        return False
    return path.is_file()


def collect_payload_files() -> list[Path]:
    paths = []
    for base in PAYLOAD_ROOTS:
        path = ROOT / base
        if path.is_dir():
            paths.extend(candidate for candidate in path.rglob("*") if include_payload(candidate))
        elif include_payload(path):
            paths.append(path)
    return sorted(set(paths), key=lambda path: path.relative_to(ROOT).as_posix())


def build_manifest(paths: list[Path]) -> dict:
    items = [
        {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}
        for path in paths
    ]
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(items),
        "total_bytes": sum(item["bytes"] for item in items),
        "files": items,
    }


def main() -> int:
    payload = build_manifest(collect_payload_files())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
