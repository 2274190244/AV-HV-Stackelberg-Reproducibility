"""Candidate rollouts and Stackelberg leader-follower solution."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence, TypeVar

import numpy as np

from .dynamics import (
    closing_speed,
    implemented_delay,
    longitudinal_ttc,
    rear_gap,
    required_gap,
    safety_margin,
    step_vehicle,
)
from .models import JointState, LatentState
from .policies import (
    AvAction,
    HvAction,
    PlanSchedule,
    instantiate_a1,
    instantiate_a2,
    instantiate_a3,
    instantiate_hv_response,
)
from .utilities import (
    av_utility,
    control_effort_score,
    efficiency_score,
    hv_final_speed_score,
    hv_position_score,
    hv_utility,
    safety_score,
)


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    time: float
    phase: int
    exposure: bool
    state: JointState
    av_requested_acceleration: float | None
    av_effective_acceleration: float | None
    hv_requested_acceleration: float | None
    hv_effective_acceleration: float | None
    gap: float
    relative_closing_speed: float
    gap_requirement: float
    margin: float
    ttc: float | None


@dataclass(frozen=True, slots=True)
class RolloutResult:
    plan: PlanSchedule
    hv_action: HvAction
    latent_state: LatentState
    trajectory: tuple[TrajectoryPoint, ...]
    merge_initiated: bool
    merge_completed: bool
    completion_time: float | None
    terminal_time: float
    terminal_status: str
    exposure_present: bool
    conflict: bool
    minimum_margin: float | None
    minimum_gap: float | None
    av_control_effort_raw: float
    hv_control_effort_raw: float
    av_control_effort_score: float
    hv_control_effort_score: float
    safety_score: float
    efficiency_score: float
    hv_speed_score: float
    hv_position_score: float
    hv_utility: float


@dataclass(frozen=True, slots=True)
class FollowerEvaluation:
    latent_state: LatentState
    rollouts: tuple[RolloutResult, ...]
    best_response: HvAction
    best_rollout: RolloutResult
    used_conflict_fallback: bool


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    action: AvAction
    trigger_time: float | None
    plan: PlanSchedule
    state_evaluations: tuple[FollowerEvaluation, ...]
    posterior_safe_probability: float | None
    expected_av_utility: float
    expected_safety_score: float
    expected_av_effort_score: float
    feasible_merge: bool
    diagnostic_only: bool


@dataclass(frozen=True, slots=True)
class DecisionSolution:
    decision_epoch: int
    candidates: tuple[CandidateEvaluation, ...]
    executable_candidates: tuple[CandidateEvaluation, ...]
    selected: CandidateEvaluation
    a2_selected_trigger_time: float | None


def latent_states_from_config(config: Mapping[str, Any]) -> tuple[LatentState, ...]:
    return tuple(
        LatentState(
            state_id=state["state_id"],
            hv_profile=state["hv_profile"],
            nominal_delay=float(state["nominal_delay_s"]),
        )
        for state in config["latent_states"]
    )


def _phase_and_exposure(
    time: float,
    trigger_time: float | None,
    transition_duration: float,
    buffer_duration: float,
) -> tuple[int, bool]:
    if trigger_time is None or time < trigger_time:
        return 0, False
    completion_time = trigger_time + transition_duration
    exposure_end = completion_time + buffer_duration
    if time > exposure_end + 1e-12:
        return 2, False
    phase = 1 if time < completion_time - 1e-12 else 2
    return phase, True


def rollout_candidate(
    *,
    plan: PlanSchedule,
    hv_action: HvAction,
    latent_state: LatentState,
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
    record_trajectory: bool = True,
) -> RolloutResult:
    """Roll out one AV plan and one HV response on the shared simulator."""

    if not math.isclose(
        current_state.time, plan.current_time, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Plan start time must match the current physical-state time")

    timing = config["timing"]
    model = config["model"]
    dt = float(timing["integration_step_s"])
    transition = float(timing["lateral_transition_s"])
    buffer = float(timing["post_merge_buffer_s"])
    vehicle_length = float(model["vehicle_length_m"])
    standstill = float(model["standstill_spacing_m"])
    headway = float(model["rear_time_headway_s"])
    minimum_speed = float(model["minimum_speed_mps"])
    maximum_speed = float(model["maximum_speed_mps"])
    response = instantiate_hv_response(
        action=hv_action,
        nominal_delay=latent_state.nominal_delay,
        evaluation_horizon=plan.evaluation_horizon,
        config=config,
    )

    interval_count_float = (plan.evaluation_horizon - current_state.time) / dt
    interval_count = round(interval_count_float)
    if not math.isclose(
        interval_count_float, interval_count, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Candidate horizon must align with the integration grid")

    state = current_state
    points: list[TrajectoryPoint] = []
    av_effort = 0.0
    hv_effort = 0.0
    exposure_margins: list[float] = []
    exposure_gaps: list[float] = []
    conflict = False
    terminal_status = "horizon"
    terminal_state = current_state
    terminal_time = current_state.time

    for local_step in range(interval_count + 1):
        time = current_state.time + local_step * dt
        state = JointState(time=time, av=state.av, hv=state.hv)
        phase, exposure = _phase_and_exposure(
            time, plan.trigger_time, transition, buffer
        )
        gap = rear_gap(state.av, state.hv, vehicle_length)
        relative_speed = closing_speed(state.av, state.hv)
        requirement = required_gap(state.hv, standstill, headway)
        margin = safety_margin(gap, requirement)
        ttc = longitudinal_ttc(gap, relative_speed, exposure=exposure)
        if exposure:
            exposure_margins.append(margin)
            exposure_gaps.append(gap)

        is_conflict = exposure and gap <= 0.0
        is_horizon = local_step == interval_count
        if is_conflict or is_horizon:
            if is_conflict:
                conflict = True
                terminal_status = "conflict"
            terminal_state = state
            terminal_time = time
            if record_trajectory:
                points.append(
                    TrajectoryPoint(
                        time=time,
                        phase=phase,
                        exposure=exposure,
                        state=state,
                        av_requested_acceleration=None,
                        av_effective_acceleration=None,
                        hv_requested_acceleration=None,
                        hv_effective_acceleration=None,
                        gap=gap,
                        relative_closing_speed=relative_speed,
                        gap_requirement=requirement,
                        margin=margin,
                        ttc=ttc,
                    )
                )
            break

        av_requested = plan.av_acceleration(time)
        hv_requested = response.hv_acceleration(time)
        next_av, av_effective = step_vehicle(
            state.av,
            av_requested,
            dt,
            minimum_speed,
            maximum_speed,
        )
        next_hv, hv_effective = step_vehicle(
            state.hv,
            hv_requested,
            dt,
            minimum_speed,
            maximum_speed,
        )
        av_effort += av_effective * av_effective * dt
        hv_effort += hv_effective * hv_effective * dt
        if record_trajectory:
            points.append(
                TrajectoryPoint(
                    time=time,
                    phase=phase,
                    exposure=exposure,
                    state=state,
                    av_requested_acceleration=av_requested,
                    av_effective_acceleration=av_effective,
                    hv_requested_acceleration=hv_requested,
                    hv_effective_acceleration=hv_effective,
                    gap=gap,
                    relative_closing_speed=relative_speed,
                    gap_requirement=requirement,
                    margin=margin,
                    ttc=ttc,
                )
            )
        state = JointState(time=time + dt, av=next_av, hv=next_hv)

    completion_time = (
        None
        if plan.trigger_time is None
        else plan.trigger_time + float(timing["lateral_transition_s"])
    )
    completed = completion_time is not None and completion_time <= terminal_time + 1e-12
    exposure_present = bool(exposure_margins)
    minimum_margin = min(exposure_margins) if exposure_margins else None
    minimum_gap = min(exposure_gaps) if exposure_gaps else None
    safety = safety_score(minimum_margin, exposure_present, config)
    efficiency = efficiency_score(completed, completion_time if completed else None, config)
    av_effort_score = control_effort_score(av_effort, "AV", config)
    hv_effort_score = control_effort_score(hv_effort, "HV", config)
    delta_hv_speed = terminal_state.hv.speed - initial_state.hv.speed
    initial_relative_position = initial_state.hv.position - initial_state.av.position
    terminal_relative_position = terminal_state.hv.position - terminal_state.av.position
    delta_relative_position = terminal_relative_position - initial_relative_position
    speed_score = hv_final_speed_score(delta_hv_speed, config)
    position_score = hv_position_score(delta_relative_position, config)
    follower_utility = hv_utility(
        safety=safety,
        speed=speed_score,
        position=position_score,
        control_cost=hv_effort_score,
        profile=latent_state.hv_profile,
        config=config,
    )
    if plan.action is AvAction.ACCELERATE and plan.trigger_time is None:
        terminal_status = "no_trigger"
    elif completed and terminal_status == "horizon":
        terminal_status = "completed"
    elif plan.merge_initiated and terminal_status == "horizon":
        terminal_status = "initiated_incomplete"
    elif not plan.merge_initiated and terminal_status == "horizon":
        terminal_status = "no_initiation"

    return RolloutResult(
        plan=plan,
        hv_action=hv_action,
        latent_state=latent_state,
        trajectory=tuple(points),
        merge_initiated=plan.merge_initiated,
        merge_completed=completed,
        completion_time=completion_time if completed else None,
        terminal_time=terminal_time,
        terminal_status=terminal_status,
        exposure_present=exposure_present,
        conflict=conflict,
        minimum_margin=minimum_margin,
        minimum_gap=minimum_gap,
        av_control_effort_raw=av_effort,
        hv_control_effort_raw=hv_effort,
        av_control_effort_score=av_effort_score,
        hv_control_effort_score=hv_effort_score,
        safety_score=safety,
        efficiency_score=efficiency,
        hv_speed_score=speed_score,
        hv_position_score=position_score,
        hv_utility=follower_utility,
    )


def _within_tolerance(value: float, reference: float, tolerance: float) -> bool:
    return abs(value - reference) <= tolerance


def rollout_candidate_summary_fast(
    *,
    plan: PlanSchedule,
    hv_action: HvAction,
    latent_state: LatentState,
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
) -> RolloutResult:
    """Compute a candidate summary without allocating trajectory-state objects."""

    if not math.isclose(
        current_state.time, plan.current_time, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Plan start time must match the current physical-state time")
    timing = config["timing"]
    model = config["model"]
    dt = float(timing["integration_step_s"])
    transition = float(timing["lateral_transition_s"])
    buffer = float(timing["post_merge_buffer_s"])
    vehicle_length = float(model["vehicle_length_m"])
    standstill = float(model["standstill_spacing_m"])
    headway = float(model["rear_time_headway_s"])
    minimum_speed = float(model["minimum_speed_mps"])
    maximum_speed = float(model["maximum_speed_mps"])
    response = instantiate_hv_response(
        action=hv_action,
        nominal_delay=latent_state.nominal_delay,
        evaluation_horizon=plan.evaluation_horizon,
        config=config,
    )
    interval_count_float = (plan.evaluation_horizon - current_state.time) / dt
    interval_count = round(interval_count_float)
    if not math.isclose(
        interval_count_float, interval_count, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Candidate horizon must align with the integration grid")

    x_a = current_state.av.position
    v_a = current_state.av.speed
    x_h = current_state.hv.position
    v_h = current_state.hv.speed
    av_effort = 0.0
    hv_effort = 0.0
    minimum_margin = math.inf
    minimum_gap = math.inf
    exposure_present = False
    conflict = False
    terminal_time = current_state.time

    for local_step in range(interval_count + 1):
        time = current_state.time + local_step * dt
        _, exposure = _phase_and_exposure(
            time, plan.trigger_time, transition, buffer
        )
        gap = x_a - x_h - vehicle_length
        requirement = standstill + headway * v_h
        margin = gap - requirement
        if exposure:
            exposure_present = True
            minimum_margin = min(minimum_margin, margin)
            minimum_gap = min(minimum_gap, gap)
        if exposure and gap <= 0.0:
            conflict = True
            terminal_time = time
            break
        if local_step == interval_count:
            terminal_time = time
            break

        av_requested = plan.av_acceleration(time)
        hv_requested = response.hv_acceleration(time)
        av_effective = min(
            max(av_requested, (minimum_speed - v_a) / dt),
            (maximum_speed - v_a) / dt,
        )
        hv_effective = min(
            max(hv_requested, (minimum_speed - v_h) / dt),
            (maximum_speed - v_h) / dt,
        )
        next_v_a = min(max(v_a + av_effective * dt, minimum_speed), maximum_speed)
        next_v_h = min(max(v_h + hv_effective * dt, minimum_speed), maximum_speed)
        av_effective = (next_v_a - v_a) / dt
        hv_effective = (next_v_h - v_h) / dt
        x_a = x_a + v_a * dt + 0.5 * av_effective * dt * dt
        x_h = x_h + v_h * dt + 0.5 * hv_effective * dt * dt
        v_a = next_v_a
        v_h = next_v_h
        av_effort += av_effective * av_effective * dt
        hv_effort += hv_effective * hv_effective * dt

    completion_target = (
        None if plan.trigger_time is None else plan.trigger_time + transition
    )
    completed = (
        completion_target is not None
        and completion_target <= terminal_time + 1e-12
    )
    margin_value = minimum_margin if exposure_present else None
    gap_value = minimum_gap if exposure_present else None
    safety = safety_score(margin_value, exposure_present, config)
    efficiency = efficiency_score(
        completed, completion_target if completed else None, config
    )
    av_effort_score = control_effort_score(av_effort, "AV", config)
    hv_effort_score = control_effort_score(hv_effort, "HV", config)
    speed_score = hv_final_speed_score(v_h - initial_state.hv.speed, config)
    initial_relative_position = initial_state.hv.position - initial_state.av.position
    position_score = hv_position_score(
        (x_h - x_a) - initial_relative_position, config
    )
    follower_utility = hv_utility(
        safety=safety,
        speed=speed_score,
        position=position_score,
        control_cost=hv_effort_score,
        profile=latent_state.hv_profile,
        config=config,
    )
    status = "conflict" if conflict else "horizon"
    if plan.action is AvAction.ACCELERATE and plan.trigger_time is None:
        status = "no_trigger"
    elif completed and status == "horizon":
        status = "completed"
    elif plan.merge_initiated and status == "horizon":
        status = "initiated_incomplete"
    elif not plan.merge_initiated and status == "horizon":
        status = "no_initiation"
    return RolloutResult(
        plan=plan,
        hv_action=hv_action,
        latent_state=latent_state,
        trajectory=(),
        merge_initiated=plan.merge_initiated,
        merge_completed=completed,
        completion_time=completion_target if completed else None,
        terminal_time=terminal_time,
        terminal_status=status,
        exposure_present=exposure_present,
        conflict=conflict,
        minimum_margin=margin_value,
        minimum_gap=gap_value,
        av_control_effort_raw=av_effort,
        hv_control_effort_raw=hv_effort,
        av_control_effort_score=av_effort_score,
        hv_control_effort_score=hv_effort_score,
        safety_score=safety,
        efficiency_score=efficiency,
        hv_speed_score=speed_score,
        hv_position_score=position_score,
        hv_utility=follower_utility,
    )


def batch_rollout_summaries(
    *,
    plan: PlanSchedule,
    representative_states: Sequence[LatentState],
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
) -> dict[tuple[float, HvAction], RolloutResult]:
    """Propagate unique delay-response combinations in one NumPy time loop."""

    if not representative_states:
        return {}
    delays = [state.nominal_delay for state in representative_states]
    if len(delays) != len(set(delays)):
        raise ValueError("Batch rollout representatives must have unique delays")
    if not math.isclose(
        current_state.time, plan.current_time, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Plan start time must match the current physical-state time")

    combinations = [
        (state, action) for state in representative_states for action in HvAction
    ]
    count = len(combinations)
    timing = config["timing"]
    model = config["model"]
    dt = float(timing["integration_step_s"])
    transition = float(timing["lateral_transition_s"])
    buffer = float(timing["post_merge_buffer_s"])
    response_duration = float(timing["response_pulse_s"])
    vehicle_length = float(model["vehicle_length_m"])
    standstill = float(model["standstill_spacing_m"])
    headway = float(model["rear_time_headway_s"])
    minimum_speed = float(model["minimum_speed_mps"])
    maximum_speed = float(model["maximum_speed_mps"])

    interval_count_float = (plan.evaluation_horizon - current_state.time) / dt
    interval_count = round(interval_count_float)
    if not math.isclose(
        interval_count_float, interval_count, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("Candidate horizon must align with the integration grid")

    x_a = np.full(count, current_state.av.position, dtype=float)
    v_a = np.full(count, current_state.av.speed, dtype=float)
    x_h = np.full(count, current_state.hv.position, dtype=float)
    v_h = np.full(count, current_state.hv.speed, dtype=float)
    active = np.ones(count, dtype=bool)
    conflict = np.zeros(count, dtype=bool)
    exposure_seen = np.zeros(count, dtype=bool)
    minimum_margin = np.full(count, np.inf, dtype=float)
    minimum_gap = np.full(count, np.inf, dtype=float)
    av_effort = np.zeros(count, dtype=float)
    hv_effort = np.zeros(count, dtype=float)
    terminal_time = np.full(count, plan.evaluation_horizon, dtype=float)
    actions = np.array(
        [
            0 if action is HvAction.YIELD else 1 if action is HvAction.MAINTAIN else 2
            for _, action in combinations
        ],
        dtype=np.int8,
    )
    onsets = np.array(
        [implemented_delay(state.nominal_delay, dt) for state, _ in combinations],
        dtype=float,
    )

    for local_step in range(interval_count + 1):
        time = current_state.time + local_step * dt
        _, exposure = _phase_and_exposure(
            time, plan.trigger_time, transition, buffer
        )
        gap = x_a - x_h - vehicle_length
        requirement = standstill + headway * v_h
        margin = gap - requirement
        if exposure:
            exposure_seen[active] = True
            minimum_margin[active] = np.minimum(
                minimum_margin[active], margin[active]
            )
            minimum_gap[active] = np.minimum(minimum_gap[active], gap[active])
            conflict_now = active & (gap <= 0.0)
            conflict[conflict_now] = True
            terminal_time[conflict_now] = time
            active[conflict_now] = False

        if local_step == interval_count:
            terminal_time[active] = time
            active[:] = False
            break
        if not active.any():
            break

        av_requested = plan.av_acceleration(time)
        hv_requested = np.zeros(count, dtype=float)
        pulse_active = (time >= onsets) & (time < onsets + response_duration)
        hv_requested[pulse_active & (actions == 0)] = float(
            model["hv_yield_acceleration_mps2"]
        )
        hv_requested[pulse_active & (actions == 2)] = float(
            model["hv_block_acceleration_mps2"]
        )

        av_minimum_acceleration = (minimum_speed - v_a) / dt
        av_maximum_acceleration = (maximum_speed - v_a) / dt
        av_effective = np.clip(
            np.full(count, av_requested, dtype=float),
            av_minimum_acceleration,
            av_maximum_acceleration,
        )
        hv_minimum_acceleration = (minimum_speed - v_h) / dt
        hv_maximum_acceleration = (maximum_speed - v_h) / dt
        hv_effective = np.clip(
            hv_requested, hv_minimum_acceleration, hv_maximum_acceleration
        )
        av_effective[~active] = 0.0
        hv_effective[~active] = 0.0
        av_effort[active] += av_effective[active] ** 2 * dt
        hv_effort[active] += hv_effective[active] ** 2 * dt
        x_a[active] += v_a[active] * dt + 0.5 * av_effective[active] * dt * dt
        x_h[active] += v_h[active] * dt + 0.5 * hv_effective[active] * dt * dt
        v_a[active] = np.clip(
            v_a[active] + av_effective[active] * dt,
            minimum_speed,
            maximum_speed,
        )
        v_h[active] = np.clip(
            v_h[active] + hv_effective[active] * dt,
            minimum_speed,
            maximum_speed,
        )

    completion_target = (
        None if plan.trigger_time is None else plan.trigger_time + transition
    )
    results: dict[tuple[float, HvAction], RolloutResult] = {}
    for index, (state, action) in enumerate(combinations):
        completed = (
            completion_target is not None
            and completion_target <= terminal_time[index] + 1e-12
        )
        exposure_present = bool(exposure_seen[index])
        margin_value = float(minimum_margin[index]) if exposure_present else None
        gap_value = float(minimum_gap[index]) if exposure_present else None
        safety = safety_score(margin_value, exposure_present, config)
        efficiency = efficiency_score(
            completed, completion_target if completed else None, config
        )
        av_effort_score = control_effort_score(float(av_effort[index]), "AV", config)
        hv_effort_score = control_effort_score(float(hv_effort[index]), "HV", config)
        speed_score = hv_final_speed_score(
            float(v_h[index] - initial_state.hv.speed), config
        )
        initial_relative_position = initial_state.hv.position - initial_state.av.position
        terminal_relative_position = float(x_h[index] - x_a[index])
        position_score = hv_position_score(
            terminal_relative_position - initial_relative_position, config
        )
        follower_utility = hv_utility(
            safety=safety,
            speed=speed_score,
            position=position_score,
            control_cost=hv_effort_score,
            profile=state.hv_profile,
            config=config,
        )
        status = "conflict" if conflict[index] else "horizon"
        if plan.action is AvAction.ACCELERATE and plan.trigger_time is None:
            status = "no_trigger"
        elif completed and status == "horizon":
            status = "completed"
        elif plan.merge_initiated and status == "horizon":
            status = "initiated_incomplete"
        elif not plan.merge_initiated and status == "horizon":
            status = "no_initiation"
        results[(state.nominal_delay, action)] = RolloutResult(
            plan=plan,
            hv_action=action,
            latent_state=state,
            trajectory=(),
            merge_initiated=plan.merge_initiated,
            merge_completed=completed,
            completion_time=completion_target if completed else None,
            terminal_time=float(terminal_time[index]),
            terminal_status=status,
            exposure_present=exposure_present,
            conflict=bool(conflict[index]),
            minimum_margin=margin_value,
            minimum_gap=gap_value,
            av_control_effort_raw=float(av_effort[index]),
            hv_control_effort_raw=float(hv_effort[index]),
            av_control_effort_score=av_effort_score,
            hv_control_effort_score=hv_effort_score,
            safety_score=safety,
            efficiency_score=efficiency,
            hv_speed_score=speed_score,
            hv_position_score=position_score,
            hv_utility=follower_utility,
        )
    return results


def best_hv_response(
    *,
    plan: PlanSchedule,
    latent_state: LatentState,
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
    record_trajectory: bool = True,
) -> FollowerEvaluation:
    """Choose the follower best response with conflict fallback and fixed ties."""

    action_by_code = {action.value: action for action in HvAction}
    rollouts = tuple(
        rollout_candidate(
            plan=plan,
            hv_action=action_by_code[code],
            latent_state=latent_state,
            current_state=current_state,
            initial_state=initial_state,
            config=config,
            record_trajectory=record_trajectory,
        )
        for code in config["solver"]["follower_dynamic_response_order"]
    )
    return _select_follower_evaluation(latent_state, rollouts, config)


def _select_follower_evaluation(
    latent_state: LatentState,
    rollouts: tuple[RolloutResult, ...],
    config: Mapping[str, Any],
) -> FollowerEvaluation:
    conflict_free = tuple(rollout for rollout in rollouts if not rollout.conflict)
    used_fallback = not conflict_free
    evaluated = conflict_free if conflict_free else rollouts
    tolerance = float(config["solver"]["utility_tie_tolerance"])
    maximum_utility = max(rollout.hv_utility for rollout in evaluated)
    tied = [
        rollout
        for rollout in evaluated
        if _within_tolerance(rollout.hv_utility, maximum_utility, tolerance)
    ]
    minimum_effort = min(rollout.hv_control_effort_raw for rollout in tied)
    tied = [
        rollout
        for rollout in tied
        if _within_tolerance(
            rollout.hv_control_effort_raw, minimum_effort, tolerance
        )
    ]
    response_order = {code: index for index, code in enumerate(config["hv_actions"]["order"])}
    selected = min(tied, key=lambda rollout: response_order[rollout.hv_action.value])
    return FollowerEvaluation(
        latent_state=latent_state,
        rollouts=rollouts,
        best_response=selected.hv_action,
        best_rollout=selected,
        used_conflict_fallback=used_fallback,
    )


def _retarget_rollout(
    rollout: RolloutResult,
    latent_state: LatentState,
    config: Mapping[str, Any],
) -> RolloutResult:
    follower_utility = hv_utility(
        safety=rollout.safety_score,
        speed=rollout.hv_speed_score,
        position=rollout.hv_position_score,
        control_cost=rollout.hv_control_effort_score,
        profile=latent_state.hv_profile,
        config=config,
    )
    return replace(
        rollout,
        latent_state=latent_state,
        hv_utility=follower_utility,
    )


def _evaluate_states_for_plan(
    *,
    plan: PlanSchedule,
    active_states: Sequence[LatentState],
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
) -> tuple[FollowerEvaluation, ...]:
    action_by_code = {action.value: action for action in HvAction}
    physical_cache: dict[tuple[float, HvAction], RolloutResult] = {}
    evaluations: list[FollowerEvaluation] = []
    for state in active_states:
        state_rollouts: list[RolloutResult] = []
        for code in config["solver"]["follower_dynamic_response_order"]:
            action = action_by_code[code]
            key = (state.nominal_delay, action)
            if key not in physical_cache:
                physical_cache[key] = rollout_candidate_summary_fast(
                    plan=plan,
                    hv_action=action,
                    latent_state=state,
                    current_state=current_state,
                    initial_state=initial_state,
                    config=config,
                )
            state_rollouts.append(
                _retarget_rollout(physical_cache[key], state, config)
            )
        evaluations.append(
            _select_follower_evaluation(state, tuple(state_rollouts), config)
        )
    return tuple(evaluations)


def _hydrate_candidate_trajectories(
    candidate: CandidateEvaluation,
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
) -> CandidateEvaluation:
    physical_cache: dict[tuple[float, HvAction], RolloutResult] = {}
    hydrated_evaluations: list[FollowerEvaluation] = []
    for evaluation in candidate.state_evaluations:
        state = evaluation.latent_state
        key = (state.nominal_delay, evaluation.best_response)
        if key not in physical_cache:
            physical_cache[key] = rollout_candidate(
                plan=candidate.plan,
                hv_action=evaluation.best_response,
                latent_state=state,
                current_state=current_state,
                initial_state=initial_state,
                config=config,
                record_trajectory=True,
            )
        hydrated = _retarget_rollout(physical_cache[key], state, config)
        rollouts = tuple(
            hydrated if rollout.hv_action is evaluation.best_response else rollout
            for rollout in evaluation.rollouts
        )
        hydrated_evaluations.append(
            replace(evaluation, rollouts=rollouts, best_rollout=hydrated)
        )
    return replace(candidate, state_evaluations=tuple(hydrated_evaluations))


def posterior_safe_probability(
    state_safe: Mapping[str, bool],
    belief: Mapping[str, float],
) -> float:
    """Sum posterior mass for states with a non-negative candidate margin."""

    missing = [state_id for state_id, probability in belief.items() if probability > 0 and state_id not in state_safe]
    if missing:
        raise ValueError(f"Missing safety classification for states: {missing}")
    return math.fsum(
        float(probability)
        for state_id, probability in belief.items()
        if probability > 0.0 and state_safe[state_id]
    )


T = TypeVar("T")


def select_a2_trigger(candidates: Sequence[T], threshold: float) -> T | None:
    """Return the unique earliest A2 candidate meeting the inclusive threshold."""

    safe = [
        candidate
        for candidate in candidates
        if candidate.posterior_safe_probability is not None
        and candidate.posterior_safe_probability >= threshold
    ]
    if not safe:
        return None
    return min(safe, key=lambda candidate: candidate.trigger_time)


def select_leader_candidate(
    candidates: Sequence[T],
    config: Mapping[str, Any],
) -> T:
    """Select the leader plan using utility, safety, effort, then action order."""

    if not candidates:
        raise ValueError("At least one executable AV candidate is required")
    tolerance = float(config["solver"]["utility_tie_tolerance"])
    maximum_utility = max(candidate.expected_av_utility for candidate in candidates)
    tied = [
        candidate
        for candidate in candidates
        if _within_tolerance(candidate.expected_av_utility, maximum_utility, tolerance)
    ]
    maximum_safety = max(candidate.expected_safety_score for candidate in tied)
    tied = [
        candidate
        for candidate in tied
        if _within_tolerance(candidate.expected_safety_score, maximum_safety, tolerance)
    ]
    minimum_effort = min(candidate.expected_av_effort_score for candidate in tied)
    tied = [
        candidate
        for candidate in tied
        if _within_tolerance(candidate.expected_av_effort_score, minimum_effort, tolerance)
    ]
    action_order = {code: index for index, code in enumerate(config["av_actions"]["order"])}
    return min(tied, key=lambda candidate: action_order[candidate.action.value])


def _validate_belief(
    belief: Mapping[str, float], config: Mapping[str, Any]
) -> tuple[LatentState, ...]:
    states = latent_states_from_config(config)
    known = {state.state_id for state in states}
    unknown = set(belief) - known
    if unknown:
        raise ValueError(f"Belief contains unknown latent states: {sorted(unknown)}")
    probabilities = [float(probability) for probability in belief.values()]
    if any(not math.isfinite(probability) or probability < 0.0 for probability in probabilities):
        raise ValueError("Belief probabilities must be finite and non-negative")
    if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Belief probabilities must sum to one")
    active_ids = {state_id for state_id, probability in belief.items() if probability > 0.0}
    return tuple(state for state in states if state.state_id in active_ids)


def _evaluate_candidate(
    *,
    plan: PlanSchedule,
    active_states: Sequence[LatentState],
    belief: Mapping[str, float],
    current_state: JointState,
    initial_state: JointState,
    av_profile: str,
    config: Mapping[str, Any],
    merge_candidate: bool,
    diagnostic_only: bool,
) -> CandidateEvaluation:
    evaluations = _evaluate_states_for_plan(
        plan=plan,
        active_states=active_states,
        current_state=current_state,
        initial_state=initial_state,
        config=config,
    )
    expected_utility_terms: list[float] = []
    expected_safety_terms: list[float] = []
    expected_effort_terms: list[float] = []
    state_safe: dict[str, bool] = {}
    margin_threshold = float(config["solver"]["merge_margin_feasible_threshold_m"])
    for evaluation in evaluations:
        probability = float(belief[evaluation.latent_state.state_id])
        rollout = evaluation.best_rollout
        state_utility = av_utility(
            safety=rollout.safety_score,
            efficiency=rollout.efficiency_score,
            control_cost=rollout.av_control_effort_score,
            profile=av_profile,
            config=config,
        )
        expected_utility_terms.append(probability * state_utility)
        expected_safety_terms.append(probability * rollout.safety_score)
        expected_effort_terms.append(probability * rollout.av_control_effort_score)
        state_safe[evaluation.latent_state.state_id] = (
            rollout.minimum_margin is not None
            and rollout.minimum_margin >= margin_threshold
            and not rollout.conflict
        )

    safe_probability = (
        posterior_safe_probability(state_safe, belief) if merge_candidate else None
    )
    threshold = float(config["belief"]["safe_probability_threshold"])
    feasible_merge = (
        merge_candidate
        and safe_probability is not None
        and safe_probability >= threshold
        and not diagnostic_only
    )
    return CandidateEvaluation(
        action=plan.action,
        trigger_time=plan.trigger_time,
        plan=plan,
        state_evaluations=evaluations,
        posterior_safe_probability=safe_probability,
        expected_av_utility=math.fsum(expected_utility_terms),
        expected_safety_score=math.fsum(expected_safety_terms),
        expected_av_effort_score=math.fsum(expected_effort_terms),
        feasible_merge=feasible_merge,
        diagnostic_only=diagnostic_only,
    )


def solve_epoch(
    *,
    current_state: JointState,
    initial_state: JointState,
    decision_epoch: int,
    av_profile: str,
    belief: Mapping[str, float],
    config: Mapping[str, Any],
) -> DecisionSolution:
    """Solve one pre-merge Stackelberg decision epoch."""

    active_states = _validate_belief(belief, config)
    if av_profile not in config["av_profiles"]:
        raise ValueError(f"Unknown AV profile: {av_profile}")
    executable_epochs = config["timing"]["executable_decision_epochs"]
    if decision_epoch not in executable_epochs:
        raise ValueError("Decision epoch is not executable")
    decision_dt = float(config["timing"]["decision_interval_s"])
    expected_time = decision_epoch * decision_dt
    if not math.isclose(current_state.time, expected_time, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("Physical-state time does not match decision epoch")

    lookahead = float(config["solver"]["a2_lookahead_s"])
    maximum_horizon = float(config["timing"]["maximum_horizon_s"])
    candidates: list[CandidateEvaluation] = []

    a1_plan = instantiate_a1(
        current_time=current_state.time,
        evaluation_horizon=current_state.time + lookahead,
        config=config,
    )
    a1 = _evaluate_candidate(
        plan=a1_plan,
        active_states=active_states,
        belief=belief,
        current_state=current_state,
        initial_state=initial_state,
        av_profile=av_profile,
        config=config,
        merge_candidate=True,
        diagnostic_only=False,
    )
    candidates.append(a1)

    later_epochs = [epoch for epoch in executable_epochs if epoch > decision_epoch]
    a2_candidates: list[CandidateEvaluation] = []
    for trigger_epoch in later_epochs:
        trigger_time = trigger_epoch * decision_dt
        plan = instantiate_a2(
            trigger_time=trigger_time,
            current_time=current_state.time,
            evaluation_horizon=trigger_time + lookahead,
            config=config,
        )
        candidate = _evaluate_candidate(
            plan=plan,
            active_states=active_states,
            belief=belief,
            current_state=current_state,
            initial_state=initial_state,
            av_profile=av_profile,
            config=config,
            merge_candidate=True,
            diagnostic_only=False,
        )
        a2_candidates.append(candidate)
        candidates.append(candidate)

    threshold = float(config["belief"]["safe_probability_threshold"])
    selected_a2 = select_a2_trigger(a2_candidates, threshold)
    if selected_a2 is None:
        no_trigger_plan = instantiate_a2(
            trigger_time=None,
            current_time=current_state.time,
            evaluation_horizon=maximum_horizon,
            config=config,
        )
        no_trigger = _evaluate_candidate(
            plan=no_trigger_plan,
            active_states=active_states,
            belief=belief,
            current_state=current_state,
            initial_state=initial_state,
            av_profile=av_profile,
            config=config,
            merge_candidate=False,
            diagnostic_only=True,
        )
        candidates.append(no_trigger)

    a3_plan = instantiate_a3(
        current_time=current_state.time,
        evaluation_horizon=maximum_horizon,
        config=config,
    )
    a3 = _evaluate_candidate(
        plan=a3_plan,
        active_states=active_states,
        belief=belief,
        current_state=current_state,
        initial_state=initial_state,
        av_profile=av_profile,
        config=config,
        merge_candidate=False,
        diagnostic_only=False,
    )
    candidates.append(a3)

    executable: list[CandidateEvaluation] = []
    if a1.feasible_merge:
        executable.append(a1)
    if selected_a2 is not None:
        executable.append(selected_a2)
    executable.append(a3)
    selected = select_leader_candidate(executable, config)
    hydrated_selected = _hydrate_candidate_trajectories(
        selected,
        current_state=current_state,
        initial_state=initial_state,
        config=config,
    )
    candidates = [
        hydrated_selected if candidate is selected else candidate
        for candidate in candidates
    ]
    executable = [
        hydrated_selected if candidate is selected else candidate
        for candidate in executable
    ]
    selected = hydrated_selected
    return DecisionSolution(
        decision_epoch=decision_epoch,
        candidates=tuple(candidates),
        executable_candidates=tuple(executable),
        selected=selected,
        a2_selected_trigger_time=(
            None if selected_a2 is None else selected_a2.trigger_time
        ),
    )
