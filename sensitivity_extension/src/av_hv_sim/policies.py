"""Discrete AV candidate plans and HV response schedules from Table 2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .dynamics import implemented_delay


class AvAction(str, Enum):
    IMMEDIATE = "A1"
    ACCELERATE = "A2"
    WAIT = "A3"


class HvAction(str, Enum):
    YIELD = "H1"
    MAINTAIN = "H2"
    BLOCK = "H3"


@dataclass(frozen=True, slots=True)
class PlanSchedule:
    action: AvAction
    current_time: float
    evaluation_horizon: float
    trigger_time: float | None
    pre_trigger_acceleration: float
    post_trigger_acceleration: float

    @property
    def merge_initiated(self) -> bool:
        return self.trigger_time is not None

    def av_acceleration(self, time: float) -> float:
        _check_schedule_time(time, self.current_time, self.evaluation_horizon)
        if self.trigger_time is None or time < self.trigger_time:
            return self.pre_trigger_acceleration
        return self.post_trigger_acceleration


@dataclass(frozen=True, slots=True)
class ResponseSchedule:
    action: HvAction
    evaluation_horizon: float
    onset_time: float | None
    pulse_end_time: float | None
    pulse_acceleration: float

    def hv_acceleration(self, time: float) -> float:
        _check_schedule_time(time, 0.0, self.evaluation_horizon)
        if self.action is HvAction.MAINTAIN:
            return 0.0
        assert self.onset_time is not None
        assert self.pulse_end_time is not None
        if self.onset_time <= time < self.pulse_end_time:
            return self.pulse_acceleration
        return 0.0


def _check_schedule_time(time: float, start: float, end: float) -> None:
    if not math.isfinite(time):
        raise ValueError("Schedule time must be finite")
    tolerance = 1e-12
    if time < start - tolerance or time > end + tolerance:
        raise ValueError(f"Schedule time {time} lies outside [{start}, {end}]")


def _validate_plan_times(current_time: float, evaluation_horizon: float) -> None:
    if not math.isfinite(current_time) or not math.isfinite(evaluation_horizon):
        raise ValueError("Plan times must be finite")
    if current_time < 0.0 or evaluation_horizon <= current_time:
        raise ValueError("Evaluation horizon must be later than a non-negative current time")


def instantiate_a1(
    *,
    current_time: float,
    evaluation_horizon: float,
    config: Mapping[str, Any],
) -> PlanSchedule:
    _validate_plan_times(current_time, evaluation_horizon)
    action = config["av_actions"]["A1"]
    return PlanSchedule(
        action=AvAction.IMMEDIATE,
        current_time=current_time,
        evaluation_horizon=evaluation_horizon,
        trigger_time=current_time,
        pre_trigger_acceleration=float(action["pre_trigger_acceleration_mps2"]),
        post_trigger_acceleration=float(action["post_trigger_acceleration_mps2"]),
    )


def instantiate_a2(
    *,
    trigger_time: float | None,
    current_time: float,
    evaluation_horizon: float,
    config: Mapping[str, Any],
) -> PlanSchedule:
    _validate_plan_times(current_time, evaluation_horizon)
    if trigger_time is not None:
        if not math.isfinite(trigger_time):
            raise ValueError("A2 trigger time must be finite")
        if trigger_time <= current_time or trigger_time > evaluation_horizon:
            raise ValueError("A2 trigger must be after the current epoch and within the horizon")
    action = config["av_actions"]["A2"]
    return PlanSchedule(
        action=AvAction.ACCELERATE,
        current_time=current_time,
        evaluation_horizon=evaluation_horizon,
        trigger_time=trigger_time,
        pre_trigger_acceleration=float(config["model"]["av_adjust_acceleration_mps2"]),
        post_trigger_acceleration=float(action["post_trigger_acceleration_mps2"]),
    )


def instantiate_a3(
    *,
    current_time: float,
    evaluation_horizon: float,
    config: Mapping[str, Any],
) -> PlanSchedule:
    _validate_plan_times(current_time, evaluation_horizon)
    action = config["av_actions"]["A3"]
    acceleration = float(action["acceleration_mps2"])
    return PlanSchedule(
        action=AvAction.WAIT,
        current_time=current_time,
        evaluation_horizon=evaluation_horizon,
        trigger_time=None,
        pre_trigger_acceleration=acceleration,
        post_trigger_acceleration=acceleration,
    )


def instantiate_hv_response(
    *,
    action: HvAction,
    nominal_delay: float,
    evaluation_horizon: float,
    config: Mapping[str, Any],
) -> ResponseSchedule:
    if not math.isfinite(evaluation_horizon) or evaluation_horizon <= 0.0:
        raise ValueError("HV response horizon must be positive and finite")
    if action is HvAction.MAINTAIN:
        return ResponseSchedule(
            action=action,
            evaluation_horizon=evaluation_horizon,
            onset_time=None,
            pulse_end_time=None,
            pulse_acceleration=float(config["model"]["hv_maintain_acceleration_mps2"]),
        )

    dt = float(config["timing"]["integration_step_s"])
    onset = implemented_delay(nominal_delay, dt)
    pulse_end = onset + float(config["timing"]["response_pulse_s"])
    if action is HvAction.YIELD:
        acceleration = float(config["model"]["hv_yield_acceleration_mps2"])
    elif action is HvAction.BLOCK:
        acceleration = float(config["model"]["hv_block_acceleration_mps2"])
    else:
        raise ValueError(f"Unsupported HV action: {action}")
    return ResponseSchedule(
        action=action,
        evaluation_horizon=evaluation_horizon,
        onset_time=onset,
        pulse_end_time=pulse_end,
        pulse_acceleration=acceleration,
    )

