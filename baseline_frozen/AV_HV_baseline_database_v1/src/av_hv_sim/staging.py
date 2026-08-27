"""Scenario-level checkpoints and deterministic final table assembly."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .identity import sha256_file
from .serialization import canonical_pretty_json_bytes
from .writers import DatabaseWriters, TableStatistics


CHECKPOINT_FILENAME = "checkpoint.json"


def assemble_csv_fragments(
    fragment_paths: Sequence[Path],
    output_path: Path,
    compression: str,
    serialization: Mapping[str, Any],
) -> TableStatistics:
    """Join canonical CSV fragments, retaining one header and one gzip stream."""

    if not fragment_paths:
        raise ValueError("At least one CSV fragment is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    content_hash = hashlib.sha256()
    row_count = 0
    expected_header: bytes | None = None
    raw = temporary.open("wb")
    if compression == "gzip":
        gzip_config = serialization["gzip"]
        target = gzip.GzipFile(
            filename=gzip_config["original_filename"],
            mode="wb",
            fileobj=raw,
            compresslevel=int(gzip_config["compresslevel"]),
            mtime=int(gzip_config["mtime"]),
        )
    elif compression == "none":
        target = raw
    else:
        raw.close()
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Unsupported compression: {compression}")

    try:
        for index, path in enumerate(fragment_paths):
            path = Path(path)
            opener = gzip.open if compression == "gzip" else open
            with opener(path, "rb") as source:
                header = source.readline()
                if not header.endswith(b"\n"):
                    raise ValueError(f"CSV fragment has no valid LF header: {path}")
                if expected_header is None:
                    expected_header = header
                    target.write(header)
                    content_hash.update(header)
                elif header != expected_header:
                    raise ValueError(f"CSV fragment header mismatch: {path}")
                while payload := source.read(1024 * 1024):
                    target.write(payload)
                    content_hash.update(payload)
                    row_count += payload.count(b"\n")
        if compression == "gzip":
            target.close()
        raw.close()
        os.replace(temporary, output_path)
    except BaseException:
        if compression == "gzip" and not target.closed:
            target.close()
        if not raw.closed:
            raw.close()
        temporary.unlink(missing_ok=True)
        raise

    return TableStatistics(
        filename=output_path.name,
        row_count=row_count,
        byte_size=output_path.stat().st_size,
        content_sha256=content_hash.hexdigest(),
        file_sha256=sha256_file(output_path),
    )


def assemble_database_fragments(
    fragment_directories: Sequence[Path],
    output_directory: Path,
    config: Mapping[str, Any],
) -> dict[str, TableStatistics]:
    """Assemble all six scientific tables in supplied scenario order."""

    output_directory = Path(output_directory)
    statistics: dict[str, TableStatistics] = {}
    for table_name in DatabaseWriters.DATA_TABLES:
        spec = config["output_tables"][table_name]
        fragment_paths = tuple(
            Path(directory) / spec["filename"] for directory in fragment_directories
        )
        statistics[table_name] = assemble_csv_fragments(
            fragment_paths,
            output_directory / spec["filename"],
            spec["compression"],
            config["serialization"],
        )
    return statistics


def write_fragment_checkpoint(
    fragment_directory: Path,
    *,
    scenario_id: str,
    config_sha256: str,
    source_tree_sha256: str,
    table_statistics: Mapping[str, TableStatistics],
) -> Path:
    """Write the completion marker last, after every fragment table closes."""

    fragment_directory = Path(fragment_directory)
    value = {
        "status": "complete",
        "scenario_id": scenario_id,
        "config_sha256": config_sha256,
        "source_tree_sha256": source_tree_sha256,
        "table_statistics": {
            name: asdict(stats) for name, stats in sorted(table_statistics.items())
        },
    }
    path = fragment_directory / CHECKPOINT_FILENAME
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_pretty_json_bytes(value, indent=2))
    os.replace(temporary, path)
    return path


def validate_fragment_checkpoint(
    fragment_directory: Path,
    *,
    expected_scenario_id: str,
    config_sha256: str,
    source_tree_sha256: str,
    config: Mapping[str, Any],
) -> bool:
    """Return true only for a complete, identity-matched, untampered fragment."""

    fragment_directory = Path(fragment_directory)
    try:
        checkpoint = json.loads(
            (fragment_directory / CHECKPOINT_FILENAME).read_text(encoding="utf-8")
        )
        if checkpoint["status"] != "complete":
            return False
        if checkpoint["scenario_id"] != expected_scenario_id:
            return False
        if checkpoint["config_sha256"] != config_sha256:
            return False
        if checkpoint["source_tree_sha256"] != source_tree_sha256:
            return False
        recorded = checkpoint["table_statistics"]
        if set(recorded) != set(DatabaseWriters.DATA_TABLES):
            return False
        for table_name in DatabaseWriters.DATA_TABLES:
            expected_filename = config["output_tables"][table_name]["filename"]
            stats = recorded[table_name]
            if stats["filename"] != expected_filename:
                return False
            path = fragment_directory / expected_filename
            if not path.is_file() or path.stat().st_size != int(stats["byte_size"]):
                return False
            if sha256_file(path) != stats["file_sha256"]:
                return False
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False
    return True
