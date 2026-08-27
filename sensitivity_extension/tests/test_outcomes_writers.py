from __future__ import annotations

import copy
import gzip
from pathlib import Path

import pandas as pd
import pytest

from av_hv_sim.conditions import run_bu, run_fb, run_ol
from av_hv_sim.config import load_config
from av_hv_sim.models import LatentState, Scenario
from av_hv_sim.outcomes import compute_run_outcomes
from av_hv_sim.writers import DatabaseWriters


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def _scenario(config: dict, scenario_id: str, margin: float) -> Scenario:
    v_a0 = 25.0
    v_h0 = 28.0
    required = config["model"]["standstill_spacing_m"] + config["model"][
        "rear_time_headway_s"
    ] * v_h0
    gap = margin + required
    length = config["model"]["vehicle_length_m"]
    return Scenario(
        scenario_id=scenario_id,
        scenario_bank_id="writer_test_bank",
        design_variant="verification",
        master_seed=config["master_seed"],
        lhs_row_index=int(scenario_id[-1]),
        lhs_unit=(0.5, 0.5, 0.5),
        v_a0=v_a0,
        closing_speed0=3.0,
        margin0=margin,
        v_h0=v_h0,
        required_gap0=required,
        gap0=gap,
        x_h0=0.0,
        x_a0=gap + length,
        vehicle_length=length,
    )


@pytest.fixture(scope="module")
def sample_data(config):
    true_state = LatentState("aggressive__0.75", "aggressive", 0.75)
    unsafe = _scenario(config, "SCN9101", -30.0)
    spacious = _scenario(config, "SCN9102", 60.0)
    traces = [
        run_ol(unsafe, "balanced", true_state, config),
        run_fb(spacious, "balanced", true_state, config),
    ]
    return [unsafe, spacious], traces


def test_no_exposure_outcomes_follow_declared_missingness(config, sample_data):
    _, traces = sample_data
    outcome = compute_run_outcomes(traces[0], config)
    assert outcome.final_deferral is True
    assert outcome.merge_initiated is False
    assert outcome.exposure_present is False
    assert outcome.minimum_margin is None
    assert outcome.minimum_gap is None
    assert outcome.minimum_ttc is None
    assert outcome.closing_exposure is False
    assert outcome.margin_violation is False
    assert outcome.critical_ttc is False
    assert outcome.conflict is False


def test_completed_outcomes_include_performance_and_effort(config, sample_data):
    _, traces = sample_data
    outcome = compute_run_outcomes(traces[1], config)
    assert outcome.merge_initiated is True
    assert outcome.merge_completed is True
    assert outcome.final_deferral is False
    assert outcome.initiation_time == pytest.approx(0.0)
    assert outcome.completion_time == pytest.approx(6.7)
    assert outcome.exposure_present is True
    assert outcome.minimum_margin is not None
    assert outcome.minimum_gap is not None
    assert outcome.av_control_effort >= 0.0
    assert outcome.hv_control_effort >= 0.0
    assert outcome.decision_count == 1


def _write_sample(output: Path, config: dict, scenarios, traces):
    with DatabaseWriters(output, config) as writers:
        for scenario in scenarios:
            writers.write_scenario(scenario)
        for trace in traces:
            writers.write_trace(trace)
    return writers.statistics


def test_relational_writers_are_byte_stable_and_linked(tmp_path, config, sample_data):
    scenarios, traces = sample_data
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_stats = _write_sample(first, config, scenarios, traces)
    second_stats = _write_sample(second, config, scenarios, traces)

    assert first_stats == second_stats
    for table_name, stats in first_stats.items():
        assert stats.content_sha256 == second_stats[table_name].content_sha256
        assert stats.file_sha256 == second_stats[table_name].file_sha256
        assert (first / stats.filename).read_bytes() == (second / stats.filename).read_bytes()

    scenarios_frame = pd.read_csv(first / "scenarios.csv")
    games = pd.read_csv(first / "game_instances.csv")
    decisions = pd.read_csv(first / "decisions.csv")
    beliefs = pd.read_csv(first / "beliefs.csv")
    trajectories = pd.read_csv(first / "trajectories.csv.gz")
    policy_pairs = pd.read_csv(first / "policy_pairs.csv.gz")

    assert len(scenarios_frame) == 2
    assert len(games) == 2
    assert games["run_id"].is_unique
    assert set(games["scenario_id"]) <= set(scenarios_frame["scenario_id"])
    assert set(decisions["run_id"]) <= set(games["run_id"])
    assert set(beliefs["run_id"]) <= set(games["run_id"])
    assert set(trajectories["run_id"]) <= set(games["run_id"])
    assert set(policy_pairs["run_id"]) <= set(games["run_id"])
    assert not policy_pairs.empty


INTERVAL_AUDIT_COLUMNS = [
    "true_interval_mean_mps2",
    "predicted_interval_acceleration_mps2",
    "observed_interval_acceleration_mps2",
    "noise_draw_mps2",
    "observation_noise_sigma_mps2",
]


def test_bu_belief_writer_interval_audit_noisy_vs_deterministic(config, tmp_path):
    true_state = LatentState("aggressive__0.75", "aggressive", 0.75)
    scenario = _scenario(config, "SCN9103", -30.0)
    expected = set(INTERVAL_AUDIT_COLUMNS) | {
        "mismatch_type",
        "posterior_entropy_nats",
        "modal_state_indicator",
    }

    # Observation-noise BU: one noisy interval mean per interval; audit populated.
    noisy = copy.deepcopy(config)
    noisy["_sensitivity_runtime"] = {
        "variant_id": "observation_noise_050",
        "noise_seed": 1101,
        "observation_noise_std_mps2": 0.5,
        "observation_likelihood_mode": "interval_mean",
    }
    trace = run_bu(scenario, "balanced", true_state, noisy)
    noisy_out = tmp_path / "noisy"
    _write_sample(noisy_out, noisy, [scenario], [trace])
    beliefs = pd.read_csv(noisy_out / "beliefs.csv")
    updated = beliefs[beliefs["update_opportunity"] == 1]
    assert expected <= set(beliefs.columns)
    assert updated[list(expected - {"mismatch_type"})].notna().all().all()
    assert (updated["observation_noise_sigma_mps2"] == 0.5).all()

    # Deterministic BU: sequence likelihood (matches the frozen baseline), so the
    # interval-scalar audit fields are NA by convention; entropy/modal still present.
    det_trace = run_bu(scenario, "balanced", true_state, config)
    det_out = tmp_path / "deterministic"
    _write_sample(det_out, config, [scenario], [det_trace])
    det_beliefs = pd.read_csv(det_out / "beliefs.csv")
    det_updated = det_beliefs[det_beliefs["update_opportunity"] == 1]
    assert expected <= set(det_beliefs.columns)
    assert det_updated[INTERVAL_AUDIT_COLUMNS].isna().all().all()
    assert det_updated[["posterior_entropy_nats", "modal_state_indicator"]].notna().all().all()


def test_gzip_payload_is_canonical_csv(config, sample_data, tmp_path):
    scenarios, traces = sample_data
    output = tmp_path / "database"
    _write_sample(output, config, scenarios, traces)
    payload = gzip.decompress((output / "trajectories.csv.gz").read_bytes())
    assert payload.startswith(b"run_id,step_index,time_s,")
    assert b"\r\n" not in payload
