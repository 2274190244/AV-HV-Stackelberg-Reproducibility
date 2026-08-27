from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from av_hv_sim.config import load_config
from av_hv_sim.models import JointState, LatentState, VehicleState
from av_hv_sim.policies import AvAction, HvAction, instantiate_a1, instantiate_a3
from av_hv_sim.solver import (
    batch_rollout_summaries,
    best_hv_response,
    latent_states_from_config,
    posterior_safe_probability,
    rollout_candidate_summary_fast,
    rollout_candidate,
    select_a2_trigger,
    select_leader_candidate,
    solve_epoch,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


@pytest.fixture
def spacious_state() -> JointState:
    return JointState(
        time=0.0,
        av=VehicleState(position=70.0, speed=25.0),
        hv=VehicleState(position=0.0, speed=25.0),
    )


@pytest.fixture
def moderate_state() -> LatentState:
    return LatentState("moderate__1.25", "moderate", 1.25)


def test_rollout_candidate_obeys_exposure_and_completion_boundaries(
    config, spacious_state, moderate_state
):
    plan = instantiate_a1(
        current_time=0.0,
        evaluation_horizon=8.7,
        config=config,
    )
    result = rollout_candidate(
        plan=plan,
        hv_action=HvAction.MAINTAIN,
        latent_state=moderate_state,
        current_state=spacious_state,
        initial_state=spacious_state,
        config=config,
    )
    assert result.merge_initiated is True
    assert result.merge_completed is True
    assert result.completion_time == pytest.approx(6.7)
    assert result.terminal_time == pytest.approx(8.7)
    assert result.exposure_present is True
    assert result.conflict is False
    assert result.trajectory[0].exposure is True
    assert result.trajectory[-1].exposure is True
    assert result.trajectory[-1].phase == 2


def test_follower_tie_order_prefers_yield_after_all_pulses_end(config, moderate_state):
    state = JointState(
        time=4.0,
        av=VehicleState(position=170.0, speed=25.0),
        hv=VehicleState(position=100.0, speed=25.0),
    )
    plan = instantiate_a3(current_time=4.0, evaluation_horizon=11.7, config=config)
    evaluation = best_hv_response(
        plan=plan,
        latent_state=moderate_state,
        current_state=state,
        initial_state=state,
        config=config,
    )
    assert evaluation.best_response is HvAction.YIELD
    assert evaluation.used_conflict_fallback is False


def test_conflict_fallback_keeps_follower_best_response_defined(config, moderate_state):
    state = JointState(
        time=0.0,
        av=VehicleState(position=4.4, speed=20.0),
        hv=VehicleState(position=0.0, speed=20.0),
    )
    plan = instantiate_a1(current_time=0.0, evaluation_horizon=8.7, config=config)
    evaluation = best_hv_response(
        plan=plan,
        latent_state=moderate_state,
        current_state=state,
        initial_state=state,
        config=config,
    )
    assert evaluation.used_conflict_fallback is True
    assert evaluation.best_response in set(HvAction)
    assert evaluation.best_rollout.conflict is True


def test_posterior_safety_probability_includes_threshold_equality():
    belief = {"safe": 0.95, "unsafe": 0.05}
    state_safe = {"safe": True, "unsafe": False}
    assert posterior_safe_probability(state_safe, belief) == pytest.approx(0.95)


def test_a2_trigger_selection_returns_unique_earliest_safe_trigger():
    candidates = [
        SimpleNamespace(trigger_time=1.5, posterior_safe_probability=0.99),
        SimpleNamespace(trigger_time=0.5, posterior_safe_probability=0.94),
        SimpleNamespace(trigger_time=1.0, posterior_safe_probability=0.95),
    ]
    selected = select_a2_trigger(candidates, threshold=0.95)
    assert selected is candidates[2]


def test_a2_trigger_selection_returns_none_when_no_trigger_is_safe():
    candidates = [
        SimpleNamespace(trigger_time=0.5, posterior_safe_probability=0.90),
        SimpleNamespace(trigger_time=1.0, posterior_safe_probability=0.94),
    ]
    assert select_a2_trigger(candidates, threshold=0.95) is None


def test_leader_tie_break_prefers_safety_then_effort_then_action_order(config):
    a1 = SimpleNamespace(
        action=AvAction.IMMEDIATE,
        expected_av_utility=0.5,
        expected_safety_score=0.7,
        expected_av_effort_score=0.2,
    )
    a2 = SimpleNamespace(
        action=AvAction.ACCELERATE,
        expected_av_utility=0.5,
        expected_safety_score=0.8,
        expected_av_effort_score=0.3,
    )
    a3 = SimpleNamespace(
        action=AvAction.WAIT,
        expected_av_utility=0.5,
        expected_safety_score=0.8,
        expected_av_effort_score=0.1,
    )
    assert select_leader_candidate([a1, a2, a3], config) is a3
    a2.expected_av_effort_score = 0.1
    assert select_leader_candidate([a1, a2, a3], config) is a2


def test_complete_information_solve_evaluates_only_true_state(config, spacious_state):
    true_state_id = "moderate__1.25"
    belief = {state_id: 0.0 for state_id in config["belief"]["state_order"]}
    belief[true_state_id] = 1.0
    solution = solve_epoch(
        current_state=spacious_state,
        initial_state=spacious_state,
        decision_epoch=0,
        av_profile="balanced",
        belief=belief,
        config=config,
    )
    assert solution.selected is not None
    assert AvAction.WAIT in {candidate.action for candidate in solution.executable_candidates}
    for candidate in solution.candidates:
        assert [evaluation.latent_state.state_id for evaluation in candidate.state_evaluations] == [
            true_state_id
        ]


def test_solver_rejects_non_normalised_belief(config, spacious_state):
    with pytest.raises(ValueError, match="sum to one"):
        solve_epoch(
            current_state=spacious_state,
            initial_state=spacious_state,
            decision_epoch=0,
            av_profile="balanced",
            belief={"moderate__1.25": 0.9},
            config=config,
        )


@pytest.mark.parametrize("action_name", ["A1", "A3"])
def test_batch_rollout_summaries_match_scalar_rollouts(
    config, spacious_state, action_name
):
    if action_name == "A1":
        plan = instantiate_a1(
            current_time=0.0, evaluation_horizon=8.7, config=config
        )
    else:
        plan = instantiate_a3(
            current_time=0.0, evaluation_horizon=11.7, config=config
        )
    representatives = []
    seen_delays = set()
    for state in latent_states_from_config(config):
        if state.nominal_delay not in seen_delays:
            representatives.append(state)
            seen_delays.add(state.nominal_delay)
    batch = batch_rollout_summaries(
        plan=plan,
        representative_states=tuple(representatives),
        current_state=spacious_state,
        initial_state=spacious_state,
        config=config,
    )
    for state in representatives:
        for response in HvAction:
            scalar = rollout_candidate(
                plan=plan,
                hv_action=response,
                latent_state=state,
                current_state=spacious_state,
                initial_state=spacious_state,
                config=config,
                record_trajectory=False,
            )
            vectorised = batch[(state.nominal_delay, response)]
            fast = rollout_candidate_summary_fast(
                plan=plan,
                hv_action=response,
                latent_state=state,
                current_state=spacious_state,
                initial_state=spacious_state,
                config=config,
            )
            assert vectorised.trajectory == ()
            for field in (
                "merge_initiated", "merge_completed", "terminal_status",
                "exposure_present", "conflict",
            ):
                assert getattr(vectorised, field) == getattr(scalar, field)
                assert getattr(fast, field) == getattr(scalar, field)
            for field in (
                "completion_time", "terminal_time", "minimum_margin", "minimum_gap",
                "av_control_effort_raw", "hv_control_effort_raw",
                "av_control_effort_score", "hv_control_effort_score", "safety_score",
                "efficiency_score", "hv_speed_score", "hv_position_score", "hv_utility",
            ):
                expected = getattr(scalar, field)
                actual = getattr(vectorised, field)
                if expected is None:
                    assert actual is None
                else:
                    assert actual == pytest.approx(expected, abs=1e-10)
                fast_actual = getattr(fast, field)
                if expected is None:
                    assert fast_actual is None
                else:
                    assert fast_actual == pytest.approx(expected, abs=1e-12)
