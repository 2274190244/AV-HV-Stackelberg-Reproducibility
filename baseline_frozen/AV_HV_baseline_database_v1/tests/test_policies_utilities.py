from __future__ import annotations

from pathlib import Path

import pytest

from av_hv_sim.config import load_config
from av_hv_sim.policies import (
    AvAction,
    HvAction,
    instantiate_a1,
    instantiate_a2,
    instantiate_a3,
    instantiate_hv_response,
)
from av_hv_sim.utilities import (
    av_utility,
    control_effort,
    control_effort_score,
    efficiency_score,
    hv_final_speed_score,
    hv_position_score,
    hv_utility,
    normalise,
    safety_score,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def test_action_enums_follow_frozen_order():
    assert [action.value for action in AvAction] == ["A1", "A2", "A3"]
    assert [action.value for action in HvAction] == ["H1", "H2", "H3"]


def test_a1_initiates_at_current_epoch_and_uses_zero_acceleration(config):
    schedule = instantiate_a1(current_time=1.5, evaluation_horizon=10.2, config=config)
    assert schedule.trigger_time == pytest.approx(1.5)
    assert schedule.merge_initiated is True
    assert schedule.av_acceleration(1.5) == pytest.approx(0.0)
    assert schedule.av_acceleration(10.1) == pytest.approx(0.0)


def test_a2_accelerates_only_before_trigger(config):
    schedule = instantiate_a2(
        trigger_time=1.0,
        current_time=0.0,
        evaluation_horizon=9.7,
        config=config,
    )
    assert schedule.av_acceleration(0.9) == pytest.approx(1.0)
    assert schedule.av_acceleration(1.0) == pytest.approx(0.0)
    assert schedule.trigger_time == pytest.approx(1.0)
    assert schedule.merge_initiated is True


def test_no_trigger_a2_is_diagnostic_noninitiating(config):
    schedule = instantiate_a2(
        trigger_time=None,
        current_time=1.0,
        evaluation_horizon=11.7,
        config=config,
    )
    assert schedule.merge_initiated is False
    assert schedule.trigger_time is None
    assert schedule.av_acceleration(1.0) == pytest.approx(1.0)
    assert schedule.av_acceleration(11.6) == pytest.approx(1.0)


def test_a3_waits_with_zero_acceleration(config):
    schedule = instantiate_a3(current_time=0.5, evaluation_horizon=3.0, config=config)
    assert schedule.merge_initiated is False
    assert schedule.trigger_time is None
    assert schedule.av_acceleration(0.5) == pytest.approx(0.0)
    assert schedule.av_acceleration(2.9) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("action", "pulse_value"),
    [(HvAction.YIELD, -2.0), (HvAction.BLOCK, 1.0)],
)
def test_hv_global_delay_is_not_restarted(config, action, pulse_value):
    response = instantiate_hv_response(
        action=action,
        nominal_delay=0.75,
        evaluation_horizon=11.7,
        config=config,
    )
    assert response.onset_time == pytest.approx(0.8)
    assert response.hv_acceleration(0.7) == pytest.approx(0.0)
    assert response.hv_acceleration(0.8) == pytest.approx(pulse_value)
    assert response.hv_acceleration(2.7) == pytest.approx(pulse_value)
    assert response.hv_acceleration(2.8) == pytest.approx(0.0)


def test_h2_maintains_throughout_rollout(config):
    response = instantiate_hv_response(
        action=HvAction.MAINTAIN,
        nominal_delay=1.25,
        evaluation_horizon=11.7,
        config=config,
    )
    assert response.hv_acceleration(0.0) == pytest.approx(0.0)
    assert response.hv_acceleration(11.6) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-1.0, 0.0), (0.0, 0.0), (5.0, 0.5), (10.0, 1.0), (12.0, 1.0)],
)
def test_fixed_linear_normalisation(value, expected):
    assert normalise(value, 0.0, 10.0) == pytest.approx(expected)


def test_safety_score_uses_margin_or_outside_exposure_score(config):
    assert safety_score(minimum_margin=15.0, exposure=True, config=config) == pytest.approx(0.5)
    assert safety_score(minimum_margin=None, exposure=False, config=config) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="margin"):
        safety_score(minimum_margin=None, exposure=True, config=config)


def test_efficiency_requires_completion_and_preserves_late_floor(config):
    transition = config["timing"]["lateral_transition_s"]
    latest = transition + config["timing"]["waiting_horizon_s"]
    assert efficiency_score(False, None, config) == pytest.approx(0.0)
    assert efficiency_score(True, transition, config) == pytest.approx(1.0)
    assert efficiency_score(True, latest, config) == pytest.approx(0.3)
    assert efficiency_score(True, transition + 1.5, config) == pytest.approx(0.65)


def test_control_effort_and_declared_normalisers(config):
    assert control_effort([1.0, -2.0, 0.0], 0.1) == pytest.approx(0.5)
    assert control_effort_score(3.0, "AV", config) == pytest.approx(1.0)
    assert control_effort_score(8.0, "HV", config) == pytest.approx(1.0)
    assert control_effort_score(1.5, "AV", config) == pytest.approx(0.5)


def test_hv_speed_and_position_scores_use_fixed_bounds(config):
    assert hv_final_speed_score(-4.0, config) == pytest.approx(0.0)
    assert hv_final_speed_score(-1.0, config) == pytest.approx(0.5)
    assert hv_final_speed_score(2.0, config) == pytest.approx(1.0)
    assert hv_position_score(-30.0, config) == pytest.approx(0.0)
    assert hv_position_score(0.0, config) == pytest.approx(0.5)
    assert hv_position_score(30.0, config) == pytest.approx(1.0)


def test_av_utility_matches_equation_9(config):
    value = av_utility(
        safety=0.8,
        efficiency=0.4,
        control_cost=0.2,
        profile="balanced",
        config=config,
    )
    assert value == pytest.approx(0.425 * 0.8 + 0.425 * 0.4 - 0.15 * 0.2)


def test_hv_utility_matches_equation_9(config):
    value = hv_utility(
        safety=0.8,
        speed=0.4,
        position=0.6,
        control_cost=0.2,
        profile="moderate",
        config=config,
    )
    assert value == pytest.approx(
        0.35 * 0.8 + 0.30 * 0.4 + 0.20 * 0.6 - 0.15 * 0.2
    )


def test_invalid_utility_inputs_fail_clearly(config):
    with pytest.raises(ValueError, match="bounds"):
        normalise(1.0, 2.0, 2.0)
    with pytest.raises(ValueError, match="positive"):
        control_effort([1.0], 0.0)
    with pytest.raises(ValueError, match="agent"):
        control_effort_score(1.0, "OTHER", config)
