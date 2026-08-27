#!/usr/bin/env python3
"""Verify every file recorded in the compact-release SHA-256 manifest."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "metadata" / "release_file_manifest.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    failures: list[str] = []
    for row in rows:
        path = ROOT / row["path"]
        if not path.is_file():
            failures.append(f"missing: {row['path']}")
            continue
        expected_size = int(row["bytes"])
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            failures.append(
                f"size mismatch: {row['path']} "
                f"(expected {expected_size}, found {actual_size})"
            )
            continue
        actual_hash = sha256(path)
        if actual_hash != row["sha256"]:
            failures.append(f"SHA-256 mismatch: {row['path']}")

    if failures:
        details = "\n".join(f"- {failure}" for failure in failures)
        raise SystemExit(f"Manifest verification FAILED:\n{details}")

    print(f"Manifest verification PASS: {len(rows)} files matched size and SHA-256.")


if __name__ == "__main__":
    main()
