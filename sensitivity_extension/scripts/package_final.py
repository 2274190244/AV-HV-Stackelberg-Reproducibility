#!/usr/bin/env python3
"""Freeze release reports/manifests first, then create the final archive.

The manifest describes payload files only and deliberately excludes every
manifest, ZIP, cache and stale release-manifest copy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_NAME = "AV_HV_sensitivity_extension_v2_corrected_results.zip"
REPORT_NAME = "AV_HV_sensitivity_execution_validation_report_v2_corrected.md"
JSON_MANIFEST = "final_manifest_v2_corrected.json"
CSV_MANIFEST = "final_manifest_v2_corrected.csv"
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".test_tmp", ".test_tmp_v2_release_2", ".test_tmp_v2_release_3", ".test_tmp_v2_release_4", ".test_tmp_v2_159", ".test_tmp_v2_final", ".mypy_cache", ".ruff_cache", ".cache", ".git", ".workbuddy-ai", "env", "venv", "node_modules"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}
MANIFEST_NAMES = {
    "analysis_manifest.json", "manifest.json", "submission_manifest.json",
    "sensitivity_manifest.json", "final_manifest.json", "final_manifest.csv",
    JSON_MANIFEST, CSV_MANIFEST,
    "final_manifest_xz.json", "final_manifest_xz.csv", "split_manifest.json",
    "final_manifest_v2_corrected.json", "final_manifest_v2_corrected.csv",
    "final_manifest_v2_corrected_xz.json", "final_manifest_v2_corrected_xz.csv",
}
REQUIRED_FREEZE_INPUTS = (
    "logs/sensitivity/execution_report.md",
    "logs/sensitivity/validation_report.md",
    "logs/sensitivity/aggregate_validation_report.md",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / ARCHIVE_NAME)
    parser.add_argument("--dry-run", action="store_true", help="Freeze report/manifests but do not create ZIP")
    return parser.parse_args()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_payload_files() -> list[Path]:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        rel = relative.as_posix()
        if any(part in EXCLUDE_PARTS or part.startswith((".test_tmp", ".pytest_tmp")) for part in relative.parts):
            continue
        if path.suffix.lower() in EXCLUDE_SUFFIXES or path.name in MANIFEST_NAMES:
            continue
        if rel.startswith("data/baseline/"):
            continue
        if rel.startswith("logs/") and not rel.startswith("logs/sensitivity/"):
            continue
        if rel.startswith("analysis/") and not rel.startswith("analysis/sensitivity/"):
            continue
        files.append(path)
    return files


def freeze_report(generated_utc: str) -> Path:
    missing = [relative for relative in REQUIRED_FREEZE_INPUTS if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"cannot freeze release report; missing {missing}")
    lines = [
        "# AV–HV Sensitivity and Robustness Extension — Execution & Validation Report", "",
        f"Generated: {generated_utc}", "",
        "This report aggregates current automated execution and validation outputs.", "",
    ]
    for relative in REQUIRED_FREEZE_INPUTS:
        path = ROOT / relative
        lines.extend(["---", "", f"## Source: {relative}", "", path.read_text(encoding="utf-8")])
    output = ROOT / REPORT_NAME
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def freeze_manifests(files: list[Path], generated_utc: str) -> dict:
    items = [
        {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}
        for path in files
    ]
    manifest = {
        "generated_utc": generated_utc,
        "archive_name": ARCHIVE_NAME,
        "manifest_scope": "payload only; manifests, ZIPs, caches and old manifests excluded",
        "file_count": len(items),
        "total_bytes": sum(item["bytes"] for item in items),
        "files": items,
    }
    (ROOT / JSON_MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (ROOT / CSV_MANIFEST).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(items)
    return manifest


def verify_frozen_payload(files: list[Path], manifest: dict) -> None:
    expected = {item["path"]: (item["bytes"], item["sha256"]) for item in manifest["files"]}
    actual_paths = {path.relative_to(ROOT).as_posix() for path in files}
    if actual_paths != set(expected):
        raise RuntimeError("payload changed after manifest freeze")
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        expected_size, expected_hash = expected[relative]
        if path.stat().st_size != expected_size or sha(path) != expected_hash:
            raise RuntimeError(f"payload changed after manifest freeze: {relative}")


def create_archive(files: list[Path], archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as output:
        for path in files:
            output.write(path, path.relative_to(ROOT).as_posix())
        output.write(ROOT / JSON_MANIFEST, JSON_MANIFEST)
        output.write(ROOT / CSV_MANIFEST, CSV_MANIFEST)
    with zipfile.ZipFile(archive) as output:
        if output.testzip() is not None:
            raise RuntimeError("archive integrity test failed")


def main() -> int:
    args = parse_args()
    generated_utc = datetime.now(timezone.utc).isoformat()
    freeze_report(generated_utc)
    files = collect_payload_files()
    manifest = freeze_manifests(files, generated_utc)
    verify_frozen_payload(files, manifest)
    if not args.dry_run:
        create_archive(files, args.archive)
        print(f"ZIP {args.archive} files={len(files):,} bytes={manifest['total_bytes']:,}")
    else:
        print(f"DRY RUN files={len(files):,} bytes={manifest['total_bytes']:,}; ZIP not created")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
