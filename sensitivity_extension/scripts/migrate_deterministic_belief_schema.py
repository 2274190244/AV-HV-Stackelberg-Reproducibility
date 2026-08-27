#!/usr/bin/env python3
"""Migrate retained deterministic BU belief tables to the corrected v2 schema.

This is a storage-only migration. It never calls the simulator and preserves every
pre-existing CSV field value. Deterministic interval-observation audit fields are
blank by design; posterior entropy and modal-state indicators are reconstructed
exactly from each stored posterior snapshot.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.sensitivity import execution_plan, load_registry

BELIEF_FILE = "beliefs_bu.csv.gz"
DERIVED_COLUMNS = {"posterior_entropy_nats", "modal_state_indicator"}
DETERMINISTIC_NA_COLUMNS = {
    "observation_interval_start_s",
    "observation_interval_end_s",
    "true_interval_mean_mps2",
    "predicted_interval_acceleration_mps2",
    "observed_interval_acceleration_mps2",
    "noise_draw_mps2",
    "observation_noise_sigma_mps2",
    "mismatch_type",
}
MIGRATION_COLUMNS = DERIVED_COLUMNS | DETERMINISTIC_NA_COLUMNS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gzip_content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_float(value: float) -> str:
    return format(value, ".12g")


def target_columns() -> list[str]:
    config = json.loads((ROOT / "config" / "frozen_config.json").read_text(encoding="utf-8"))
    return ["variant_id", "execution_seed", *config["output_tables"]["beliefs"]["columns"]]


def write_group(writer: csv.writer, rows: list[list[str]], header: list[str], target: list[str]) -> None:
    posterior_index = header.index("posterior_probability")
    probabilities = [float(row[posterior_index]) for row in rows]
    if len(probabilities) != 9:
        raise ValueError(f"belief snapshot must contain nine latent states; got {len(probabilities)}")
    if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("stored posterior snapshot does not sum to one")
    entropy = -math.fsum(p * math.log(p) for p in probabilities if p > 0.0)
    modal_probability = max(probabilities)
    old_index = {name: index for index, name in enumerate(header)}
    for row, probability in zip(rows, probabilities, strict=True):
        output = []
        for column in target:
            if column in old_index:
                output.append(row[old_index[column]])
            elif column == "posterior_entropy_nats":
                output.append(format_float(entropy))
            elif column == "modal_state_indicator":
                output.append("1" if math.isclose(probability, modal_probability, rel_tol=0.0, abs_tol=1e-15) else "0")
            elif column in DETERMINISTIC_NA_COLUMNS:
                output.append("")
            else:
                raise ValueError(f"no migration rule for new column {column}")
        writer.writerow(output)


def transform(source: Path, temporary: Path, target: list[str]) -> tuple[int, list[str]]:
    row_count = 0
    with gzip.open(source, "rt", encoding="utf-8", newline="") as input_stream:
        reader = csv.reader(input_stream)
        header = next(reader)
        if len(header) != len(set(header)):
            raise ValueError("source belief header contains duplicate columns")
        missing_new = [column for column in target if column not in header]
        if set(missing_new) != MIGRATION_COLUMNS:
            raise ValueError(f"unexpected source schema; missing={missing_new}")
        if [column for column in target if column not in MIGRATION_COLUMNS] != header:
            raise ValueError("existing belief columns are not in the canonical relative order")
        run_index = header.index("run_id")
        epoch_index = header.index("decision_epoch")
        current_key: tuple[str, str] | None = None
        group: list[list[str]] = []
        with temporary.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as output_stream:
                    writer = csv.writer(output_stream, lineterminator="\n")
                    writer.writerow(target)
                    for row in reader:
                        if len(row) != len(header):
                            raise ValueError(f"malformed source row {row_count + 2}")
                        key = (row[run_index], row[epoch_index])
                        if current_key is not None and key != current_key:
                            write_group(writer, group, header, target)
                            row_count += len(group)
                            group = []
                        current_key = key
                        group.append(row)
                    if group:
                        write_group(writer, group, header, target)
                        row_count += len(group)
    return row_count, header


def migrate_execution(variant: dict, seed: int, *, apply: bool) -> dict:
    directory = ROOT / "data" / "sensitivity" / variant["variant_id"] / f"seed_{seed:04d}"
    source = directory / BELIEF_FILE
    complete_path = directory / "complete.json"
    if not source.is_file() or not complete_path.is_file():
        raise FileNotFoundError(directory)
    metadata = json.loads(complete_path.read_text(encoding="utf-8"))
    entry = metadata.get("tables", {}).get("beliefs_bu", {})
    before = {
        "bytes": source.stat().st_size,
        "file_sha256": sha256_file(source),
        "content_sha256": gzip_content_sha256(source),
        "row_count": int(entry.get("row_count", -1)),
    }
    if entry.get("file_sha256") != before["file_sha256"]:
        raise ValueError(f"source hash differs from complete.json: {directory}")

    target = target_columns()
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        existing_header = next(csv.reader(stream))
    if existing_header == target:
        return {
            "variant_id": variant["variant_id"], "execution_seed": seed,
            "status": "ALREADY_CURRENT", "applied": False, "before": before, "after": before,
        }

    temporary = source.with_name(source.name + ".schema_v2.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        row_count, old_header = transform(source, temporary, target)
        after = {
            "bytes": temporary.stat().st_size,
            "file_sha256": sha256_file(temporary),
            "content_sha256": gzip_content_sha256(temporary),
            "row_count": row_count,
        }
        if row_count != before["row_count"]:
            raise ValueError(f"row-count drift: {row_count} != {before['row_count']}")
        with gzip.open(temporary, "rt", encoding="utf-8", newline="") as stream:
            if next(csv.reader(stream)) != target:
                raise ValueError("migrated header does not equal corrected schema")
        result = {
            "variant_id": variant["variant_id"], "execution_seed": seed,
            "status": "PASS", "applied": bool(apply),
            "old_columns": old_header, "new_columns": target,
            "before": before, "after": after,
            "scientific_fields_preserved": old_header,
            "deterministic_na_columns": sorted(DETERMINISTIC_NA_COLUMNS),
            "derived_columns": sorted(DERIVED_COLUMNS),
        }
        if apply:
            os.replace(temporary, source)
            entry.update({
                "byte_size": after["bytes"],
                "content_sha256": after["content_sha256"],
                "file_sha256": after["file_sha256"],
                "filename": BELIEF_FILE,
                "row_count": after["row_count"],
            })
            metadata["storage_schema_migration"] = {
                "name": "deterministic-belief-audit-v2",
                "simulation_rerun": False,
                "scientific_fields_preserved": True,
            }
            metadata_temp = complete_path.with_name(complete_path.name + ".migration.tmp")
            metadata_temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(metadata_temp, complete_path)
            audit_path = directory / "belief_schema_migration_report.json"
            audit_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Atomically replace tables and update complete.json")
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--report", type=Path, default=ROOT / "logs" / "sensitivity" / "deterministic_belief_schema_migration.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    registry = load_registry(ROOT / "config" / "sensitivity" / "sensitivity_registry.json")
    selected = set(args.variant)
    results = []
    failures = []
    for variant, seed in execution_plan(registry):
        if float(variant.get("observation_noise_std_mps2", 0.0)) != 0.0:
            continue
        if selected and variant["variant_id"] not in selected:
            continue
        try:
            result = migrate_execution(variant, seed, apply=args.apply)
            if result["status"] != "ALREADY_CURRENT":
                results.append(result)
        except Exception as error:
            failures.append({"variant_id": variant["variant_id"], "execution_seed": seed, "error": repr(error)})
    report = {
        "status": "PASS" if not failures else "FAIL",
        "mode": "apply" if args.apply else "dry-run",
        "migrated_or_migratable": len(results),
        "failures": failures,
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "mode", "migrated_or_migratable", "failures")}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
