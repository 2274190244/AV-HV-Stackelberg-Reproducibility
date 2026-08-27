"""Longitudinal kinematics and safety-state definitions."""

from __future__ import annotations

import math

from .models import VehicleState


def step_vehicle(
    state: VehicleState,
    requested_acceleration: float,
    dt: float,
    minimum_speed: float,
    maximum_speed: float,
) -> tuple[VehicleState, float]:
    """Apply Equation (2a)-(2c), clipping acceleration at speed bounds."""

    values = (
        state.position,
        state.speed,
        requested_acceleration,
        dt,
        minimum_speed,
        maximum_speed,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Dynamics arguments must be finite")
    if dt <= 0.0:
        raise ValueError("Integration step must be positive")
    if minimum_speed >= maximum_speed:
        raise ValueError("Speed bounds must be strictly increasing")

    # A registered scenario may start marginally outside an operational speed
    # bound (e.g. preserved AV speed plus a remapped closing speed).  The same
    # acceleration-clipping equations below deterministically return it to the
    # declared interval in one integration step.  In-bound baseline states are
    # therefore byte-for-byte numerically unchanged.
    minimum_acceleration = (minimum_speed - state.speed) / dt
    maximum_acceleration = (maximum_speed - state.speed) / dt
    effective = min(max(requested_acceleration, minimum_acceleration), maximum_acceleration)
    next_speed = state.speed + effective * dt
    next_speed = min(max(next_speed, minimum_speed), maximum_speed)
    effective = (next_speed - state.speed) / dt
    next_position = (
        state.position + state.speed * dt + 0.5 * effective * dt * dt
    )
    return VehicleState(position=next_position, speed=next_speed), effective


def implemented_delay(nominal_delay: float, dt: float) -> float:
    """Map a nominal delay to the first integration instant at or after it."""

    if not math.isfinite(nominal_delay) or nominal_delay < 0.0:
        raise ValueError("Nominal delay must be finite and non-negative")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("Integration step must be positive and finite")
    ratio = nominal_delay / dt
    steps = math.ceil(math.nextafter(ratio, -math.inf))
    return steps * dt


def rear_gap(av: VehicleState, hv: VehicleState, vehicle_length: float) -> float:
    """Return bumper-to-bumper rear gap d = x_A - x_H - L."""

    if vehicle_length <= 0.0:
        raise ValueError("Vehicle length must be positive")
    return av.position - hv.position - vehicle_length


def closing_speed(av: VehicleState, hv: VehicleState) -> float:
    """Return positive closing speed when the HV is faster than the AV."""

    return hv.speed - av.speed


def required_gap(
    hv: VehicleState,
    standstill_spacing: float,
    time_headway: float,
) -> float:
    """Return the operational rear-gap requirement s_jam + h v_H."""

    if standstill_spacing < 0.0 or time_headway < 0.0:
        raise ValueError("Spacing and headway parameters must be non-negative")
    return standstill_spacing + time_headway * hv.speed


def safety_margin(gap: float, gap_requirement: float) -> float:
    """Return realised rear-gap margin m = d - d_req."""

    return gap - gap_requirement


def longitudinal_ttc(
    gap: float,
    relative_closing_speed: float,
    *,
    exposure: bool,
) -> float | None:
    """Return Equation (12) TTC only for positive-gap closing exposure."""

    if not exposure or gap <= 0.0 or relative_closing_speed <= 0.0:
        return None
    return gap / relative_closing_speed

