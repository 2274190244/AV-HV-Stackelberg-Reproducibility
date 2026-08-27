from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from av_hv_sim.sensitivity import (
    _farthest_point_subset,
    build_scenarios,
    load_registry,
    resolve_variant_config,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = pd.read_csv(ROOT / "data" / "baseline" / "scenarios.csv")
BASE_CONFIG = json.loads((ROOT / "config" / "frozen_config.json").read_text())
REGISTRY_PATH = ROOT / "config" / "sensitivity" / "sensitivity_registry.json"
REGISTRY = load_registry(REGISTRY_PATH)
UNIT_COLUMNS = ["lhs_u_v_a", "lhs_u_closing_speed", "lhs_u_safety_margin"]
SCIENTIFIC_COLUMNS = [
    "master_seed",
    "lhs_row_index",
    *UNIT_COLUMNS,
    "v_a_initial_mps",
    "closing_speed_initial_mps",
    "safety_margin_initial_m",
    "v_h_initial_mps",
    "required_gap_initial_m",
    "rear_gap_initial_m",
    "x_h_initial_m",
    "x_a_initial_m",
    "vehicle_length_m",
]


def _variant(variant_id: str) -> dict:
    return next(item for item in REGISTRY["variants"] if item["variant_id"] == variant_id)


def _build(variant_id: str):
    variant = _variant(variant_id)
    config = resolve_variant_config(BASE_CONFIG, variant, noise_seed=0)
    return variant, build_scenarios(project_root=ROOT, config=config, variant=variant)


def _scientific_tuple(scenario) -> tuple:
    return (
        scenario.master_seed,
        scenario.lhs_row_index,
        *scenario.lhs_unit,
        scenario.v_a0,
        scenario.closing_speed0,
        scenario.margin0,
        scenario.v_h0,
        scenario.required_gap0,
        scenario.gap0,
        scenario.x_h0,
        scenario.x_a0,
        scenario.vehicle_length,
    )


def _baseline_scientific_tuple(row) -> tuple:
    return tuple(getattr(row, column) for column in SCIENTIFIC_COLUMNS)


def test_bank_1000_is_500_exact_baseline_rows_plus_500_seed_3031_rows():
    variant, scenarios = _build("bank_1000_augmented")
    assert len(scenarios) == 1000
    assert variant["scenario_spec"]["augmentation_seed"] == 3031
    assert [scenario.scenario_id for scenario in scenarios] == [f"SCN{i:04d}" for i in range(1, 1001)]

    for scenario, row in zip(scenarios[:500], BASELINE.itertuples(index=False), strict=True):
        assert scenario.scenario_id == row.scenario_id
        assert _scientific_tuple(scenario) == _baseline_scientific_tuple(row)

    sampler = qmc.LatinHypercube(
        d=3,
        scramble=True,
        strength=1,
        optimization=None,
        rng=np.random.default_rng(3031),
    )
    expected_unit = sampler.random(n=500)
    assert np.array([scenario.lhs_unit for scenario in scenarios[500:]]) == pytest.approx(expected_unit, abs=0.0)
    assert [scenario.lhs_row_index for scenario in scenarios[500:]] == list(range(500, 1000))


def test_bank_250_membership_and_all_scientific_values_are_exact_baseline_copies():
    _, scenarios = _build("bank_250_coverage")
    unit = BASELINE[UNIT_COLUMNS].to_numpy(float)
    expected_membership = _farthest_point_subset(unit, 250)

    assert len(scenarios) == 250
    assert [scenario.scenario_id for scenario in scenarios] == BASELINE.iloc[expected_membership].scenario_id.tolist()
    assert [scenario.lhs_row_index for scenario in scenarios] == BASELINE.iloc[expected_membership].lhs_row_index.tolist()
    for scenario, row in zip(scenarios, BASELINE.iloc[expected_membership].itertuples(index=False), strict=True):
        assert _scientific_tuple(scenario) == _baseline_scientific_tuple(row)


def test_challenging_exactly_preserves_ids_order_lhs_and_av_coordinate_and_remaps_only_two_axes():
    variant, scenarios = _build("scenario_challenging")
    bounds = variant["scenario_spec"]["bounds"]
    assert bounds["closing_speed_initial_mps"] == [0.0, 4.0]
    assert bounds["safety_margin_initial_m"] == [-20.0, 5.0]

    expected_closing = 4.0 * BASELINE.lhs_u_closing_speed.to_numpy(float)
    expected_margin = -20.0 + 25.0 * BASELINE.lhs_u_safety_margin.to_numpy(float)
    assert [scenario.scenario_id for scenario in scenarios] == BASELINE.scenario_id.tolist()
    assert [scenario.lhs_row_index for scenario in scenarios] == BASELINE.lhs_row_index.tolist()
    assert np.array([scenario.lhs_unit for scenario in scenarios]) == pytest.approx(BASELINE[UNIT_COLUMNS].to_numpy(float), abs=0.0)
    assert np.array([scenario.v_a0 for scenario in scenarios]) == pytest.approx(BASELINE.v_a_initial_mps.to_numpy(float), abs=0.0)
    assert np.array([scenario.closing_speed0 for scenario in scenarios]) == pytest.approx(expected_closing, abs=0.0)
    assert np.array([scenario.margin0 for scenario in scenarios]) == pytest.approx(expected_margin, abs=0.0)

    closing = np.array([scenario.closing_speed0 for scenario in scenarios])
    margin = np.array([scenario.margin0 for scenario in scenarios])
    assert np.all((0.0 <= closing) & (closing < 4.0))
    assert np.all((-20.0 <= margin) & (margin < 5.0))
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    assert np.quantile(closing, quantiles) == pytest.approx(np.quantile(expected_closing, quantiles), abs=0.0)
    assert np.quantile(margin, quantiles) == pytest.approx(np.quantile(expected_margin, quantiles), abs=0.0)
    for dimension in range(3):
        assert sorted(int(scenario.lhs_unit[dimension] * 500) for scenario in scenarios) == list(range(500))

    model = BASE_CONFIG["model"]
    assert sum(scenario.v_h0 > model["maximum_speed_mps"] for scenario in scenarios) == 6
    assert max(scenario.v_h0 for scenario in scenarios) == pytest.approx(33.854039833408, abs=1e-12)
    for scenario in scenarios:
        assert scenario.v_h0 == pytest.approx(scenario.v_a0 + scenario.closing_speed0, abs=0.0)
        assert scenario.required_gap0 == pytest.approx(model["standstill_spacing_m"] + model["rear_time_headway_s"] * scenario.v_h0, abs=0.0)
        assert scenario.gap0 == pytest.approx(scenario.margin0 + scenario.required_gap0, abs=0.0)
        assert scenario.x_a0 == pytest.approx(scenario.x_h0 + scenario.gap0 + scenario.vehicle_length, abs=0.0)


def test_registry_builder_and_every_per_variant_json_are_exactly_consistent(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("build_sensitivity_registry", ROOT / "scripts" / "build_sensitivity_registry.py")
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder, "OUT", tmp_path)
    builder.main()

    committed = json.loads(REGISTRY_PATH.read_text())
    rebuilt = json.loads((tmp_path / "sensitivity_registry.json").read_text())
    assert rebuilt == committed
    assert [item["variant_id"] for item in rebuilt["variants"]] == [item["variant_id"] for item in committed["variants"]]
    for item in committed["variants"]:
        variant_id = item["variant_id"]
        committed_variant = json.loads((ROOT / "config" / "sensitivity" / "variants" / f"{variant_id}.json").read_text())
        rebuilt_variant = json.loads((tmp_path / "variants" / f"{variant_id}.json").read_text())
        assert committed_variant == item
        assert rebuilt_variant == item

    uniform = next(item for item in committed["variants"] if item["variant_id"] == "prior_uniform")
    assert uniform["config_overrides"]["belief"]["prior_anchor_state_id"] == "moderate__1.25"
    assert uniform["config_overrides"]["belief"]["prior_probabilities"] == [1 / 9] * 9
    resolved = resolve_variant_config(BASE_CONFIG, uniform, noise_seed=0)
    assert resolved["belief"]["prior_anchor_state_id"] == "moderate__1.25"
