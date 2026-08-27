from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from av_hv_sim.beliefs import initial_belief, point_mass_belief, update_belief
from av_hv_sim.conditions import run_ci, run_fb, run_matched_cell
from av_hv_sim.config import ConfigError, load_config, validate_config
from av_hv_sim.dynamics import implemented_delay, longitudinal_ttc, step_vehicle
from av_hv_sim.models import LatentState, Scenario, VehicleState
from av_hv_sim.outcomes import compute_run_outcomes
from av_hv_sim.policies import AvAction, HvAction, instantiate_a1
from av_hv_sim.solver import (
    best_hv_response,
    posterior_safe_probability,
    select_a2_trigger,
    solve_epoch,
)
from av_hv_sim.validation import (
    APPENDIX_C_TEST_AREAS,
    action_support_check,
    classify_paired_adverse,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def _scenario(config, scenario_id, margin):
    v_a0, v_h0 = 25.0, 28.0
    required = 2.0 + 1.5 * v_h0
    gap = required + margin
    length = config["model"]["vehicle_length_m"]
    return Scenario(
        scenario_id, "appendix_c", "verification", config["master_seed"], 0,
        (0.5, 0.5, 0.5), v_a0, 3.0, margin, v_h0, required, gap, 0.0,
        gap + length, length,
    )


@pytest.fixture(scope="module")
def true_state():
    return LatentState("aggressive__0.75", "aggressive", 0.75)


@pytest.fixture(scope="module")
def unsafe(config):
    return _scenario(config, "SCN9201", -30.0)


@pytest.fixture(scope="module")
def spacious(config):
    return _scenario(config, "SCN9202", 60.0)


@pytest.fixture(scope="module")
def matched(config, unsafe, true_state):
    return run_matched_cell(
        scenario=unsafe,
        av_profile="balanced",
        true_latent_state=true_state,
        config=config,
    )


def test_appendix_c_registry_contains_exactly_thirty_areas():
    assert len(APPENDIX_C_TEST_AREAS) == 30
    assert len(set(APPENDIX_C_TEST_AREAS)) == 30


def test_appendix_c_01_kinematics():
    state, effective = step_vehicle(VehicleState(0.0, 10.0), 2.0, 0.1, 0.0, 33.3)
    assert state.position == pytest.approx(1.01)
    assert state.speed == pytest.approx(10.2)
    assert effective == pytest.approx(2.0)


def test_appendix_c_02_acceleration_bounds():
    state, _ = step_vehicle(VehicleState(0.0, 33.25), 1.0, 0.1, 0.0, 33.3)
    assert 0.0 <= state.speed <= 33.3


def test_appendix_c_03_closing_speed_logic():
    assert longitudinal_ttc(10.0, 0.0, exposure=True) is None
    assert longitudinal_ttc(10.0, -1.0, exposure=True) is None


def test_appendix_c_04_safety_boundary(config, spacious, true_state):
    trace = run_ci(spacious, "balanced", true_state, config)
    assert trace.decisions[0].solution.candidates[0].feasible_merge is True


def test_appendix_c_05_infeasible_merge(config, unsafe, true_state):
    belief = point_mass_belief(true_state.state_id, config)
    solution = solve_epoch(
        current_state=unsafe.initial_state,
        initial_state=unsafe.initial_state,
        decision_epoch=0,
        av_profile="balanced",
        belief=belief.as_dict(),
        config=config,
    )
    assert all(
        candidate.action is AvAction.WAIT or not candidate.feasible_merge
        for candidate in solution.executable_candidates
    )
    assert solution.selected.action is AvAction.WAIT


def test_appendix_c_06_a2_no_trigger(matched):
    solution = matched["FB"].decisions[0].solution
    assert any(
        candidate.action is AvAction.ACCELERATE
        and candidate.trigger_time is None
        and candidate.diagnostic_only
        for candidate in solution.candidates
    )


def test_appendix_c_07_response_onset_timing():
    assert [implemented_delay(delay, 0.1) for delay in (0.75, 1.25, 1.5)] == pytest.approx(
        [0.8, 1.3, 1.5]
    )


def test_appendix_c_08_tie_handling(config):
    candidates = [
        type("Candidate", (), {"trigger_time": 1.0, "posterior_safe_probability": 0.95})(),
        type("Candidate", (), {"trigger_time": 0.5, "posterior_safe_probability": 0.95})(),
    ]
    assert select_a2_trigger(candidates, 0.95) is candidates[1]


def test_appendix_c_09_conflict_fallback(config, true_state):
    state = _scenario(config, "SCN9299", -44.1).initial_state
    plan = instantiate_a1(current_time=0.0, evaluation_horizon=8.7, config=config)
    evaluation = best_hv_response(
        plan=plan, latent_state=true_state, current_state=state,
        initial_state=state, config=config,
    )
    assert evaluation.used_conflict_fallback
    assert evaluation.best_rollout.conflict


def test_appendix_c_10_open_loop_execution_branch(matched):
    trace = matched["OL"]
    assert len(trace.decisions) == 1
    assert trace.decisions[0].execution_status == "open_loop_frozen"


def test_appendix_c_11_complete_information_invariant(config, spacious, true_state):
    trace = run_ci(spacious, "balanced", true_state, config)
    outcome = compute_run_outcomes(trace, config)
    assert not outcome.conflict
    assert outcome.minimum_margin is None or outcome.minimum_margin >= 0.0


def test_appendix_c_12_outcome_denominators(config, matched):
    outcome = compute_run_outcomes(matched["OL"], config)
    assert not outcome.exposure_present
    assert outcome.minimum_ttc is None
    assert not outcome.critical_ttc


def test_appendix_c_13_belief_normalisation(config):
    prior = initial_belief(config)
    predictions = {state_id: [0.0] for state_id in prior.state_order}
    posterior, _ = update_belief(
        prior=prior, observed=[0.1], predicted_by_state=predictions,
        config=config, epoch=1,
    )
    assert math.fsum(posterior.probabilities) == pytest.approx(1.0)


def test_appendix_c_14_complete_information_point_mass(matched, true_state):
    assert all(
        record.posterior.probability(true_state.state_id) == pytest.approx(1.0)
        for record in matched["CI"].belief_records
    )


def test_appendix_c_15_frozen_belief_baseline(config, matched):
    prior = initial_belief(config).probabilities
    assert all(record.posterior.probabilities == prior for record in matched["FB"].belief_records)
    assert len(matched["FB"].decisions) > len(matched["OL"].decisions)


def test_appendix_c_16_prior_support(config):
    bad = copy.deepcopy(config)
    bad["belief"]["prior_probabilities"][0] = 0.0
    bad["belief"]["prior_probabilities"][1] += 0.05
    with pytest.raises(ConfigError, match="strictly positive"):
        validate_config(bad, ROOT / "config" / "config.schema.json")


def test_appendix_c_17_posterior_safety_screen():
    assert posterior_safe_probability({"a": True, "b": False}, {"a": 0.95, "b": 0.05}) == pytest.approx(0.95)


def test_appendix_c_18_commitment_boundary(config, spacious, true_state):
    trace = run_fb(spacious, "balanced", true_state, config)
    assert trace.decisions[0].merge_initiated
    assert len(trace.decisions) == 1


def test_appendix_c_19_belief_isolation_contrast():
    assert classify_paired_adverse(True, False) == (True, False)
    assert classify_paired_adverse(False, True) == (False, True)
    assert classify_paired_adverse(True, True) == (False, False)


def test_appendix_c_20_initial_epoch_ordering(config, matched):
    prior = initial_belief(config).probabilities
    for condition in ("OL", "FB", "BU"):
        assert matched[condition].belief_records[0].posterior.probabilities == prior


def test_appendix_c_21_observation_intervals(matched):
    trace = matched["BU"]
    assert [record.epoch for record in trace.belief_records] == list(range(7))
    assert len({point.time for point in trace.trajectory}) == len(trace.trajectory)


def test_appendix_c_22_prior_independence(config):
    first = initial_belief(config)
    second = initial_belief(config)
    assert first == second
    assert first.probability("moderate__1.25") == pytest.approx(0.6)


def test_appendix_c_23_candidate_plan_parity(matched):
    signatures = []
    for condition in ("OL", "FB", "BU"):
        solution = matched[condition].decisions[0].solution
        signatures.append(tuple((c.action, c.trigger_time) for c in solution.candidates))
    assert signatures[0] == signatures[1] == signatures[2]


def test_appendix_c_24_learning_opportunity(config, spacious, true_state):
    trace = run_fb(spacious, "balanced", true_state, config)
    assert trace.decisions[0].selected_action is AvAction.IMMEDIATE
    assert trace.decisions[0].update_opportunity is False


def test_appendix_c_25_posterior_safe_a2_trigger():
    candidates = [
        type("Candidate", (), {"trigger_time": 0.5, "posterior_safe_probability": 0.9})(),
        type("Candidate", (), {"trigger_time": 1.0, "posterior_safe_probability": 0.96})(),
        type("Candidate", (), {"trigger_time": 1.5, "posterior_safe_probability": 1.0})(),
    ]
    assert select_a2_trigger(candidates, 0.95).trigger_time == pytest.approx(1.0)


def test_appendix_c_26_open_loop_waiting_schedule(matched):
    trace = matched["OL"]
    assert trace.decisions[0].selected_action is AvAction.WAIT
    assert trace.trajectory[-1].time == pytest.approx(3.0)


def test_appendix_c_27_terminal_posterior_ordering(matched):
    trace = matched["BU"]
    assert trace.belief_records[-1].epoch == 6
    assert trace.belief_records[-1].terminal_only
    assert max(decision.epoch for decision in trace.decisions) == 5


def test_appendix_c_28_index_separation(matched):
    trace = matched["FB"]
    assert [decision.epoch for decision in trace.decisions] == list(range(6))
    times = [point.time for point in trace.trajectory]
    assert all(b - a == pytest.approx(0.1) for a, b in zip(times, times[1:]))


def test_appendix_c_29_no_exposure_outcomes(config, matched):
    outcome = compute_run_outcomes(matched["OL"], config)
    assert outcome.minimum_margin is None
    assert outcome.minimum_gap is None
    assert outcome.minimum_ttc is None
    assert not any((outcome.margin_violation, outcome.critical_ttc, outcome.conflict))


def test_appendix_c_30_action_support_and_dominance():
    passing = action_support_check([AvAction.IMMEDIATE, AvAction.ACCELERATE, AvAction.WAIT])
    failing = action_support_check([AvAction.IMMEDIATE, AvAction.WAIT])
    assert passing.passed
    assert not failing.passed
    assert "A2" in failing.details
