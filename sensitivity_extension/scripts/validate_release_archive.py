#!/usr/bin/env python3
"""Clean-room validation of a corrected sensitivity release archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

MANIFEST_JSON = "final_manifest.json"
MANIFEST_CSV = "final_manifest.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def safe_members(archive: zipfile.ZipFile) -> list[str]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate ZIP member names")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "" in path.parts:
            raise RuntimeError(f"unsafe ZIP member: {name}")
    return names


def validate_archive(path: Path) -> dict:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as archive:
        names = safe_members(archive)
        bad_crc = archive.testzip()
        if bad_crc is not None:
            raise RuntimeError(f"ZIP CRC failure: {bad_crc}")
        if MANIFEST_JSON not in names or MANIFEST_CSV not in names:
            raise RuntimeError("release manifests missing")
        manifest = json.loads(archive.read(MANIFEST_JSON))
        csv_rows = list(csv.DictReader(archive.read(MANIFEST_CSV).decode("utf-8").splitlines()))
        json_rows = manifest.get("files", [])
        json_map = {row["path"]: (int(row["bytes"]), row["sha256"]) for row in json_rows}
        csv_map = {row["path"]: (int(row["bytes"]), row["sha256"]) for row in csv_rows}
        if json_map != csv_map:
            raise RuntimeError("JSON and CSV manifests differ")
        forbidden = {MANIFEST_JSON, MANIFEST_CSV}
        if forbidden & set(json_map):
            raise RuntimeError("manifest self-reference detected")
        payload_names = set(names) - forbidden
        if payload_names != set(json_map):
            missing = sorted(set(json_map) - payload_names)[:10]
            extra = sorted(payload_names - set(json_map))[:10]
            raise RuntimeError(f"payload set mismatch; missing={missing}; extra={extra}")

        with tempfile.TemporaryDirectory(prefix="av_hv_release_") as temporary:
            root = Path(temporary)
            archive.extractall(root)
            failures = []
            for relative, (expected_size, expected_hash) in json_map.items():
                target = root / Path(*PurePosixPath(relative).parts)
                if not target.is_file() or target.stat().st_size != expected_size or sha256_file(target) != expected_hash:
                    failures.append(relative)
            if failures:
                raise RuntimeError(f"clean-room payload hash failures: {failures[:10]}")
            required = {
                "analysis/sensitivity/tables/validation_summary.csv",
                "logs/sensitivity/aggregate_validation_report.md",
                "docs/AV_HV_sensitivity_supporting_materials.docx",
            }
            for index in range(1, 7):
                required.add(f"analysis/sensitivity/figures/figure_s{index}_" + {
                    1: "completion_deferral", 2: "three_matched_contrasts",
                    3: "noise_median_iqr", 4: "four_mismatch_tests",
                    5: "waiting_2x2", 6: "belief_learning",
                }[index] + ".png")
                required.add(f"analysis/sensitivity/figures/figure_s{index}_" + {
                    1: "completion_deferral", 2: "three_matched_contrasts",
                    3: "noise_median_iqr", 4: "four_mismatch_tests",
                    5: "waiting_2x2", 6: "belief_learning",
                }[index] + ".pdf")
            missing_required = sorted(required - payload_names)
            if missing_required:
                raise RuntimeError(f"required corrected deliverables missing: {missing_required}")

    return {
        "status": "PASS",
        "archive": str(path),
        "archive_bytes": path.stat().st_size,
        "payload_files": len(json_map),
        "manifest_self_reference": False,
        "clean_room_hash_failures": 0,
    }


def main() -> int:
    args = parse_args()
    report_path = args.report or args.archive.with_suffix(".clean_room_validation.json")
    try:
        report = validate_archive(args.archive)
        code = 0
    except Exception as error:
        report = {"status": "FAIL", "archive": str(args.archive.resolve()), "error": repr(error)}
        code = 1
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
