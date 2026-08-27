from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from av_hv_sim.config import load_config
from av_hv_sim.metadata import (
    build_dictionary_rows,
    derive_execution_config,
    write_dictionary,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.json"


def test_pilot_config_is_complete_valid_and_does_not_mutate_baseline():
    baseline = load_config(CONFIG_PATH)
    original = copy.deepcopy(baseline)

    pilot = derive_execution_config(
        baseline,
        scenario_count=50,
        expected_run_count=5_400,
        design_variant="pilot",
        scenario_bank_id="pilot_lhs_50_seed_2026_v1",
        config_status="pilot",
    )

    assert baseline == original
    assert pilot["master_seed"] == 2026
    assert pilot["experiment"]["scenario_count"] == 50
    assert pilot["experiment"]["expected_run_count"] == 5_400
    assert pilot["experiment"]["design_variant"] == "pilot"
    assert pilot["experiment"]["scenario_bank_id"] == "pilot_lhs_50_seed_2026_v1"
    assert pilot["config_status"] == "pilot"


def test_dictionary_has_one_row_for_every_declared_column():
    config = load_config(CONFIG_PATH)
    rows = build_dictionary_rows(config)
    expected = {
        (table_name, column)
        for table_name, spec in config["output_tables"].items()
        for column in spec["columns"]
    }
    observed = {(row["table"], row["variable"]) for row in rows}

    assert observed == expected
    assert all(row["definition"].strip() for row in rows)
    assert all(row["data_type"] in {"string", "integer", "float", "boolean"} for row in rows)
    assert all(row["role"].strip() for row in rows)
    assert all(row["missing_value_rule"].strip() for row in rows)
    assert all(row["methodology_source"].strip() for row in rows)


def test_dictionary_writer_is_byte_stable(tmp_path):
    config = load_config(CONFIG_PATH)
    one = tmp_path / "one.csv"
    two = tmp_path / "two.csv"

    first = write_dictionary(config, one)
    second = write_dictionary(config, two)

    assert one.read_bytes() == two.read_bytes()
    assert first.content_sha256 == second.content_sha256
    assert first.file_sha256 == second.file_sha256
    frame = pd.read_csv(one)
    assert list(frame.columns) == config["output_tables"]["dictionary"]["columns"]


def test_full_pilot_snapshot_is_json_serialisable():
    baseline = load_config(CONFIG_PATH)
    pilot = derive_execution_config(
        baseline,
        scenario_count=50,
        expected_run_count=5_400,
        design_variant="pilot",
        scenario_bank_id="pilot_lhs_50_seed_2026_v1",
        config_status="pilot",
    )

    encoded = json.dumps(pilot, sort_keys=True, allow_nan=False)
    assert '"master_seed": 2026' in encoded
