from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from av_hv_sim.config import ConfigError, load_config, validate_config
from av_hv_sim.identity import sha256_bytes, source_tree_sha256
from av_hv_sim.serialization import (
    canonical_csv_bytes,
    canonical_json_bytes,
    write_deterministic_gzip,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.json"


@pytest.fixture
def config() -> dict:
    return load_config(CONFIG)


def _write_config(tmp_path: Path, value: dict) -> Path:
    schema = ROOT / "config" / "config.schema.json"
    (tmp_path / "config.schema.json").write_bytes(schema.read_bytes())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value), encoding="utf-8", newline="\n")
    return path


def test_baseline_config_loads_and_has_no_runtime_defaults(config):
    assert config["master_seed"] == 2026
    assert config["experiment"]["scenario_count"] == 500
    assert config["experiment"]["expected_run_count"] == 54_000
    assert config["lhs"]["dimension_order"] == [
        "v_a_initial_mps",
        "closing_speed_initial_mps",
        "safety_margin_initial_m",
    ]
    assert set(config["information_conditions"]) == {"CI", "OL", "FB", "BU"}
    assert "{scenario_id}" in config["experiment"]["run_id_template"]
    assert "{run_id}" in config["experiment"]["belief_id_template"]
    assert config["serialization"]["gzip"]["mtime"] == 0
    assert config["serialization"]["float_format"] == ".12g"


def test_json_object_key_order_is_not_model_semantics(tmp_path, config):
    sorted_value = json.loads(
        json.dumps(config, sort_keys=True, ensure_ascii=False)
    )

    reloaded = load_config(_write_config(tmp_path, sorted_value))

    assert reloaded["experiment"]["av_profile_order"] == [
        "safety_oriented",
        "balanced",
        "efficiency_oriented",
    ]


def test_config_rejects_unknown_keys(tmp_path, config):
    value = copy.deepcopy(config)
    value["undeclared"] = 1
    with pytest.raises(ConfigError, match=r"Additional properties|additional properties"):
        load_config(_write_config(tmp_path, value))


def test_config_rejects_missing_required_key(tmp_path, config):
    value = copy.deepcopy(config)
    del value["model"]["vehicle_length_m"]
    with pytest.raises(ConfigError, match=r"required property"):
        load_config(_write_config(tmp_path, value))


def test_config_rejects_invalid_weight_sum(config):
    value = copy.deepcopy(config)
    value["av_profiles"]["balanced"]["weights"]["safety"] = 0.5
    with pytest.raises(ConfigError, match=r"Weights for AV profile balanced"):
        validate_config(value, ROOT / "config" / "config.schema.json")


def test_config_rejects_zero_prior_support(config):
    value = copy.deepcopy(config)
    value["belief"]["prior_probabilities"][0] = 0.0
    value["belief"]["prior_probabilities"][1] += 0.05
    with pytest.raises(ConfigError, match=r"strictly positive"):
        validate_config(value, ROOT / "config" / "config.schema.json")


def test_config_rejects_incompatible_time_grid(config):
    value = copy.deepcopy(config)
    value["timing"]["decision_interval_s"] = 0.55
    with pytest.raises(ConfigError, match=r"integer multiple"):
        validate_config(value, ROOT / "config" / "config.schema.json")


def test_canonical_json_is_key_order_independent():
    left = {"b": 2, "a": [1, {"y": False, "x": None}]}
    right = {"a": [1, {"x": None, "y": False}], "b": 2}
    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert canonical_json_bytes(left).endswith(b"}")


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json_bytes({"invalid": float("nan")})


def test_canonical_csv_has_stable_order_and_format():
    frame = pd.DataFrame(
        {
            "flag": [True, False],
            "value": [1.23456789012345, float("nan")],
            "id": ["B", "A"],
        }
    )
    payload = canonical_csv_bytes(
        frame,
        columns=["id", "value", "flag"],
        sort_by=["id"],
    )
    assert payload == b"id,value,flag\nA,,0\nB,1.23456789012,1\n"


def test_gzip_is_byte_stable(tmp_path):
    payload = b"a,b\n1,2\n"
    one = tmp_path / "one.csv.gz"
    two = tmp_path / "two.csv.gz"
    write_deterministic_gzip(payload, one, compresslevel=6, mtime=0)
    write_deterministic_gzip(payload, two, compresslevel=6, mtime=0)
    assert one.read_bytes() == two.read_bytes()
    assert gzip.decompress(one.read_bytes()) == payload
    assert sha256_bytes(one.read_bytes()) == hashlib.sha256(one.read_bytes()).hexdigest()


def test_source_tree_hash_depends_on_paths_and_bytes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_text("one\n", encoding="utf-8", newline="\n")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8", newline="\n")
    include = [Path("a"), Path("b.txt")]
    first = source_tree_sha256(tmp_path, include)
    second = source_tree_sha256(tmp_path, list(reversed(include)))
    assert first == second
    (tmp_path / "b.txt").write_text("changed\n", encoding="utf-8", newline="\n")
    assert source_tree_sha256(tmp_path, include) != first
