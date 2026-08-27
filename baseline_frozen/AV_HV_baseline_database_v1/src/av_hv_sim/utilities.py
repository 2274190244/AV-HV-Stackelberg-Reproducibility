"""Fixed-normalisation utility components from Equations (7)-(9)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping


def normalise(value: float, lower: float, upper: float) -> float:
    """Apply clipped linear normalisation N(z; z_min, z_max)."""

    if not all(math.isfinite(item) for item in (value, lower, upper)):
        raise ValueError("Normalisation inputs must be finite")
    if lower >= upper:
        raise ValueError("Normalisation bounds must be strictly increasing")
    return min(max((value - lower) / (upper - lower), 0.0), 1.0)


def safety_score(
    minimum_margin: float | None,
    exposure: bool,
    config: Mapping[str, Any],
) -> float:
    """Return Equation (8a), including the declared no-exposure convention."""

    if not exposure:
        return float(config["utility"]["outside_exposure_safety_score"])
    if minimum_margin is None:
        raise ValueError("An exposure trajectory requires a minimum margin")
    lower, upper = config["utility"]["safety_margin_bounds_m"]
    return normalise(float(minimum_margin), float(lower), float(upper))


def efficiency_score(
    completed: bool,
    completion_time: float | None,
    config: Mapping[str, Any],
) -> float:
    """Return Equation (8b): zero if incomplete and eta-to-one if completed."""

    if not completed:
        return 0.0
    if completion_time is None or not math.isfinite(completion_time):
        raise ValueError("A completed merge requires a finite completion time")
    transition = float(config["timing"]["lateral_transition_s"])
    latest = transition + float(config["timing"]["waiting_horizon_s"])
    eta = float(config["utility"]["minimum_completed_merge_efficiency"])
    timing_score = 1.0 - normalise(float(completion_time), transition, latest)
    return eta + (1.0 - eta) * timing_score


def control_effort(effective_accelerations: Iterable[float], dt: float) -> float:
    """Integrate squared effective acceleration using the declared left sum."""

    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("Control-effort integration step must be positive and finite")
    values = [float(value) for value in effective_accelerations]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Control-effort accelerations must be finite")
    return math.fsum(value * value * dt for value in values)


def control_effort_score(
    raw_effort: float,
    agent: str,
    config: Mapping[str, Any],
) -> float:
    if agent == "AV":
        bounds = config["utility"]["av_control_effort_bounds_m2_s3"]
    elif agent == "HV":
        bounds = config["utility"]["hv_control_effort_bounds_m2_s3"]
    else:
        raise ValueError("Control-effort agent must be AV or HV")
    return normalise(float(raw_effort), float(bounds[0]), float(bounds[1]))


def hv_final_speed_score(delta_speed: float, config: Mapping[str, Any]) -> float:
    bounds = config["utility"]["hv_final_speed_change_bounds_mps"]
    return normalise(float(delta_speed), float(bounds[0]), float(bounds[1]))


def hv_position_score(delta_relative_position: float, config: Mapping[str, Any]) -> float:
    bounds = config["utility"]["hv_position_change_bounds_m"]
    return normalise(
        float(delta_relative_position), float(bounds[0]), float(bounds[1])
    )


def av_utility(
    *,
    safety: float,
    efficiency: float,
    control_cost: float,
    profile: str,
    config: Mapping[str, Any],
) -> float:
    weights = config["av_profiles"][profile]["weights"]
    return (
        float(weights["safety"]) * safety
        + float(weights["efficiency"]) * efficiency
        - float(weights["control_cost"]) * control_cost
    )


def hv_utility(
    *,
    safety: float,
    speed: float,
    position: float,
    control_cost: float,
    profile: str,
    config: Mapping[str, Any],
) -> float:
    weights = config["hv_profiles"][profile]["weights"]
    return (
        float(weights["safety"]) * safety
        + float(weights["speed"]) * speed
        + float(weights["position"]) * position
        - float(weights["control_cost"]) * control_cost
    )

