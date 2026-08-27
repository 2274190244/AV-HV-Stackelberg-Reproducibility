#!/usr/bin/env python3
"""Build a deterministic SHA-256 inventory for the corrected compact release."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "metadata" / "release_file_manifest.csv"
INFO = ROOT / "metadata" / "release_manifest_info.json"
EXCLUDED_NAMES = {MANIFEST.name, INFO.name}
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    paths = sorted(
        (
            path for path in ROOT.rglob("*")
            if path.is_file()
            and path.name not in EXCLUDED_NAMES
            and path.suffix != ".pyc"
            and not (set(path.relative_to(ROOT).parts) & EXCLUDED_PARTS)
        ),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )
    rows = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in paths
    ]
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    INFO.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count_excluding_manifest_metadata": len(rows),
        "note": "Manifest excludes itself, release_manifest_info.json, Python bytecode and cache directories.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} entries to {MANIFEST}")


if __name__ == "__main__":
    main()
