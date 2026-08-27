from __future__ import annotations

import math
from pathlib import Path

import pytest

from av_hv_sim.beliefs import initial_belief
from av_hv_sim.conditions import (
    run_bu,
    run_ci,
    run_fb,
    run_matched_cell,
    run_ol,
)
from av_hv_sim.config import load_config
from av_hv_sim.models import LatentState, Scenario
from av_hv_sim.policies import AvAction


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def _scenario(config: dict, scenario_id: str, margin: float, gap: float) -> Scenario:
    v_a0 = 25.0
    v_h0 = 28.0
    required = config["model"]["standstill_spacing_m"] + config["model"][
        "rear_time_headway_s"
    ] * v_h0
    assert margin == pytest.approx(gap - required)
    length = config["model"]["vehicle_length_m"]
    return Scenario(
        scenario_id=scenario_id,
        scenario_bank_id="unit_test_bank",
        design_variant="verification",
        master_seed=config["master_seed"],
        lhs_row_index=0,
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
def unsafe_scenario(config) -> Scenario:
    return _scenario(config, "SCN9001", margin=-30.0, gap=14.0)


@pytest.fixture(scope="module")
def spacious_scenario(config) -> Scenario:
    return _scenario(config, "SCN9002", margin=60.0, gap=104.0)


@pytest.fixture(scope="module")
def true_state() -> LatentState:
    return LatentState("aggressive__0.75", "aggressive", 0.75)


@pytest.fixture(scope="module")
def unsafe_traces(config, unsafe_scenario, true_state):
    return run_matched_cell(
        scenario=unsafe_scenario,
        av_profile="balanced",
        true_latent_state=true_state,
        config=config,
    )


def test_matched_cell_contains_four_conditions_with_common_initial_state(unsafe_traces):
    assert list(unsafe_traces) == ["CI", "OL", "FB", "BU"]
    initial_states = [trace.initial_state for trace in unsafe_traces.values()]
    assert all(state == initial_states[0] for state in initial_states)
    assert len({trace.key.run_id for trace in unsafe_traces.values()}) == 4


def test_ci_belief_remains_a_point_mass(config, unsafe_scenario, true_state):
    trace = run_ci(unsafe_scenario, "balanced", true_state, config)
    for record in trace.belief_records:
        assert record.posterior.probability(true_state.state_id) == pytest.approx(1.0)
        assert sum(probability > 0.0 for probability in record.posterior.probabilities) == 1


def test_open_loop_solves_once_and_freezes_full_wait_schedule(unsafe_traces):
    trace = unsafe_traces["OL"]
    assert len(trace.decisions) == 1
    assert trace.decisions[0].selected_action is AvAction.WAIT
    assert trace.terminal_status == "final_deferral"
    assert trace.trajectory[-1].time == pytest.approx(3.0)
    assert len(trace.belief_records) == 1


def test_frozen_belief_feedback_resolves_from_own_state_but_never_updates(
    config, unsafe_traces
):
    trace = unsafe_traces["FB"]
    prior = initial_belief(config).probabilities
    assert len(trace.decisions) == 6
    assert all(record.posterior.probabilities == prior for record in trace.belief_records)
    assert all(record.log_likelihoods is None for record in trace.belief_records)


def test_bu_updates_posterior_before_later_solves(unsafe_traces):
    trace = unsafe_traces["BU"]
    assert len(trace.decisions) == 6
    assert any(record.log_likelihoods is not None for record in trace.belief_records[1:])
    assert any(
        record.posterior.probabilities != trace.belief_records[0].posterior.probabilities
        for record in trace.belief_records[1:]
    )
    assert all(
        math.isclose(math.fsum(record.posterior.probabilities), 1.0)
        for record in trace.belief_records
    )


def test_terminal_update_does_not_create_seventh_action(unsafe_traces):
    trace = unsafe_traces["BU"]
    assert max(decision.epoch for decision in trace.decisions) == 5
    assert trace.terminal_belief_epoch == 6
    assert trace.belief_records[-1].terminal_only is True
    assert trace.belief_records[-1].posterior.epoch == 6


def test_global_response_onset_clock_is_not_reset_by_replanning(unsafe_traces):
    trace = unsafe_traces["FB"]
    positive_acceleration_times = [
        point.time
        for point in trace.trajectory
        if point.hv_effective_acceleration is not None
        and point.hv_effective_acceleration > 0.5
    ]
    assert positive_acceleration_times
    assert min(positive_acceleration_times) == pytest.approx(0.8)


def test_commitment_stops_replanning(config, spacious_scenario, true_state):
    trace = run_fb(spacious_scenario, "balanced", true_state, config)
    assert trace.decisions[0].selected_action is AvAction.IMMEDIATE
    assert trace.decisions[0].merge_initiated is True
    assert len(trace.decisions) == 1
    assert len(trace.belief_records) == 1
    assert trace.trajectory[-1].time == pytest.approx(8.7)


def test_bu_does_not_update_after_commitment(config, spacious_scenario, true_state):
    trace = run_bu(spacious_scenario, "balanced", true_state, config)
    assert len(trace.decisions) == 1
    assert trace.decisions[0].merge_initiated is True
    assert len(trace.belief_records) == 1
    assert trace.belief_records[0].update_opportunity is False
    assert trace.belief_records[0].observation_audit is None


def test_condition_entry_points_match_shared_kernel(
    config, unsafe_scenario, true_state, unsafe_traces
):
    assert run_ol(unsafe_scenario, "balanced", true_state, config) == unsafe_traces["OL"]
    assert run_fb(unsafe_scenario, "balanced", true_state, config) == unsafe_traces["FB"]
    assert run_bu(unsafe_scenario, "balanced", true_state, config) == unsafe_traces["BU"]
