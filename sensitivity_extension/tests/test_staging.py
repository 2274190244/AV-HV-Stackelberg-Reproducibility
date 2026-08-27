from __future__ import annotations

import gzip
from pathlib import Path

from av_hv_sim.config import load_config
from av_hv_sim.metadata import write_json
from av_hv_sim.serialization import write_deterministic_gzip
from av_hv_sim.staging import (
    assemble_csv_fragments,
    validate_fragment_checkpoint,
    write_fragment_checkpoint,
)
from av_hv_sim.writers import TableStatistics


ROOT = Path(__file__).resolve().parents[1]


def test_plain_fragment_assembly_is_ordered_and_byte_stable(tmp_path):
    config = load_config(ROOT / "config" / "config.json")
    one = tmp_path / "one.csv"
    two = tmp_path / "two.csv"
    one.write_bytes(b"id,value\n1,a\n2,b\n")
    two.write_bytes(b"id,value\n3,c\n")

    first = assemble_csv_fragments(
        (one, two), tmp_path / "first.csv", "none", config["serialization"]
    )
    second = assemble_csv_fragments(
        (one, two), tmp_path / "second.csv", "none", config["serialization"]
    )

    assert (tmp_path / "first.csv").read_bytes() == b"id,value\n1,a\n2,b\n3,c\n"
    assert (tmp_path / "first.csv").read_bytes() == (tmp_path / "second.csv").read_bytes()
    assert first.row_count == 3
    assert first.file_sha256 == second.file_sha256


def test_gzip_fragment_assembly_uses_one_deterministic_stream(tmp_path):
    config = load_config(ROOT / "config" / "config.json")
    gzip_config = config["serialization"]["gzip"]
    one = tmp_path / "one.csv.gz"
    two = tmp_path / "two.csv.gz"
    for path, payload in (
        (one, b"id,value\n1,a\n"),
        (two, b"id,value\n2,b\n"),
    ):
        write_deterministic_gzip(
            payload,
            path,
            compresslevel=gzip_config["compresslevel"],
            mtime=gzip_config["mtime"],
        )

    first = assemble_csv_fragments(
        (one, two), tmp_path / "first.csv.gz", "gzip", config["serialization"]
    )
    second = assemble_csv_fragments(
        (one, two), tmp_path / "second.csv.gz", "gzip", config["serialization"]
    )

    assert gzip.decompress((tmp_path / "first.csv.gz").read_bytes()) == b"id,value\n1,a\n2,b\n"
    assert (tmp_path / "first.csv.gz").read_bytes() == (tmp_path / "second.csv.gz").read_bytes()
    assert first.row_count == 2
    assert first.content_sha256 == second.content_sha256
    assert first.file_sha256 == second.file_sha256


def test_fragment_checkpoint_detects_tampering(tmp_path):
    config = load_config(ROOT / "config" / "config.json")
    fragment = tmp_path / "SCN0001"
    fragment.mkdir()
    statistics = {}
    for table_name in ("scenarios", "game_instances", "decisions", "beliefs", "trajectories", "policy_pairs"):
        filename = config["output_tables"][table_name]["filename"]
        path = fragment / filename
        path.write_bytes((table_name + "\n").encode())
        from av_hv_sim.identity import sha256_file

        digest = sha256_file(path)
        statistics[table_name] = TableStatistics(filename, 0, path.stat().st_size, digest, digest)

    write_fragment_checkpoint(
        fragment,
        scenario_id="SCN0001",
        config_sha256="config-hash",
        source_tree_sha256="source-hash",
        table_statistics=statistics,
    )
    assert validate_fragment_checkpoint(
        fragment,
        expected_scenario_id="SCN0001",
        config_sha256="config-hash",
        source_tree_sha256="source-hash",
        config=config,
    )

    (fragment / config["output_tables"]["scenarios"]["filename"]).write_bytes(b"tampered\n")
    assert not validate_fragment_checkpoint(
        fragment,
        expected_scenario_id="SCN0001",
        config_sha256="config-hash",
        source_tree_sha256="source-hash",
        config=config,
    )
