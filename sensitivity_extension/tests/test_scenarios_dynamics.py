from __future__ import annotations

import math
from pathlib import Path

import pytest

from av_hv_sim.config import load_config
from av_hv_sim.dynamics import (
    closing_speed,
    implemented_delay,
    longitudinal_ttc,
    rear_gap,
    required_gap,
    safety_margin,
    step_vehicle,
)
from av_hv_sim.models import VehicleState
from av_hv_sim.scenario_design import generate_scenarios


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def test_lhs_is_reproducible_stratified_and_not_reordered(config):
    first = generate_scenarios(config, 500)
    second = generate_scenarios(config, 500)
    assert first == second
    assert [scenario.scenario_id for scenario in first] == [
        f"SCN{index:04d}" for index in range(1, 501)
    ]
    assert [scenario.lhs_row_index for scenario in first] == list(range(500))
    for dimension in range(3):
        bins = sorted(int(scenario.lhs_unit[dimension] * 500) for scenario in first)
        assert bins == list(range(500))


def test_lhs_seed_2026_has_frozen_first_row_fingerprint(config):
    scenario = generate_scenarios(config, 500)[0]
    assert scenario.lhs_unit == pytest.approx(
        (0.8572346176455593, 0.8259591187880484, 0.5761360702074615),
        abs=1e-15,
    )


def test_lhs_values_stay_inside_declared_half_open_bounds(config):
    scenarios = generate_scenarios(config, 500)
    names = config["lhs"]["dimension_order"]
    for scenario in scenarios:
        values = (scenario.v_a0, scenario.closing_speed0, scenario.margin0)
        for name, value in zip(names, values, strict=True):
            lower, upper = config["lhs"]["bounds"][name]
            assert lower <= value < upper


def test_derived_initial_state_matches_equations_3a_and_3b(config):
    scenario = generate_scenarios(config, 1)[0]
    model = config["model"]
    assert scenario.v_h0 == pytest.approx(scenario.v_a0 + scenario.closing_speed0)
    assert scenario.required_gap0 == pytest.approx(
        model["standstill_spacing_m"] + model["rear_time_headway_s"] * scenario.v_h0
    )
    assert scenario.gap0 == pytest.approx(scenario.margin0 + scenario.required_gap0)
    assert scenario.x_h0 == pytest.approx(model["initial_hv_position_m"])
    assert scenario.x_a0 == pytest.approx(
        scenario.x_h0 + scenario.gap0 + model["vehicle_length_m"]
    )


@pytest.mark.parametrize(
    ("nominal", "expected"),
    [(0.75, 0.8), (1.25, 1.3), (1.50, 1.5)],
)
def test_delay_quantisation_uses_first_grid_instant_at_or_after_nominal(nominal, expected):
    assert implemented_delay(nominal, 0.1) == pytest.approx(expected)


def test_constant_acceleration_step_is_hand_calculable():
    next_state, effective = step_vehicle(
        VehicleState(position=0.0, speed=10.0),
        requested_acceleration=2.0,
        dt=0.1,
        minimum_speed=0.0,
        maximum_speed=33.3,
    )
    assert effective == pytest.approx(2.0)
    assert next_state.speed == pytest.approx(10.2)
    assert next_state.position == pytest.approx(1.01)


def test_speed_cap_clips_effective_acceleration():
    next_state, effective = step_vehicle(
        VehicleState(position=0.0, speed=33.25),
        requested_acceleration=1.0,
        dt=0.1,
        minimum_speed=0.0,
        maximum_speed=33.3,
    )
    assert effective == pytest.approx(0.5)
    assert next_state.speed == pytest.approx(33.3)
    assert next_state.position == pytest.approx(3.3275)


def test_out_of_bound_initial_speed_returns_to_bound_in_one_step():
    upper, effective_upper = step_vehicle(
        VehicleState(position=0.0, speed=33.854),
        requested_acceleration=1.0,
        dt=0.1,
        minimum_speed=0.0,
        maximum_speed=33.3,
    )
    lower, effective_lower = step_vehicle(
        VehicleState(position=0.0, speed=-0.2),
        requested_acceleration=-1.0,
        dt=0.1,
        minimum_speed=0.0,
        maximum_speed=33.3,
    )
    assert upper.speed == pytest.approx(33.3)
    assert effective_upper == pytest.approx((33.3 - 33.854) / 0.1)
    assert lower.speed == pytest.approx(0.0)
    assert effective_lower == pytest.approx(2.0)


def test_zero_speed_boundary_clips_braking():
    next_state, effective = step_vehicle(
        VehicleState(position=5.0, speed=0.1),
        requested_acceleration=-2.0,
        dt=0.1,
        minimum_speed=0.0,
        maximum_speed=33.3,
    )
    assert effective == pytest.approx(-1.0)
    assert next_state.speed == pytest.approx(0.0)
    assert next_state.position == pytest.approx(5.005)


def test_gap_closing_required_gap_and_margin_definitions():
    av = VehicleState(position=50.0, speed=20.0)
    hv = VehicleState(position=10.0, speed=23.0)
    gap = rear_gap(av, hv, vehicle_length=4.5)
    assert gap == pytest.approx(35.5)
    assert closing_speed(av, hv) == pytest.approx(3.0)
    requirement = required_gap(hv, standstill_spacing=2.0, time_headway=1.5)
    assert requirement == pytest.approx(36.5)
    assert safety_margin(gap, requirement) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("gap", "closing", "exposure", "expected"),
    [
        (15.0, 3.0, True, 5.0),
        (15.0, 0.0, True, None),
        (15.0, -1.0, True, None),
        (0.0, 2.0, True, None),
        (15.0, 3.0, False, None),
    ],
)
def test_longitudinal_ttc_reporting_boundary(gap, closing, exposure, expected):
    result = longitudinal_ttc(gap, closing, exposure=exposure)
    if expected is None:
        assert result is None
    else:
        assert math.isclose(result, expected)


def test_invalid_dynamics_arguments_fail_clearly():
    with pytest.raises(ValueError, match="positive"):
        implemented_delay(0.75, 0.0)
    with pytest.raises(ValueError, match="positive"):
        step_vehicle(VehicleState(0.0, 1.0), 0.0, 0.0, 0.0, 33.3)
    with pytest.raises(ValueError, match="bounds"):
        step_vehicle(VehicleState(0.0, 1.0), 0.0, 0.1, 2.0, 1.0)
