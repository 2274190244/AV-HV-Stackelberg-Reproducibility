"""Run-level outcome definitions from Section 4.7 and Appendix A3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .beliefs import belief_entropy
from .conditions import RunTrace
from .policies import AvAction, HvAction


@dataclass(frozen=True, slots=True)
class RunOutcome:
    final_av_action: AvAction
    final_trigger_time: float | None
    realised_hv_response: HvAction
    merge_initiated: bool
    merge_completed: bool
    final_deferral: bool
    temporary_wait_count: int
    initiation_time: float | None
    completion_time: float | None
    waiting_time: float | None
    evaluation_end_time: float
    exposure_present: bool
    closing_exposure: bool
    minimum_margin: float | None
    margin_violation: bool
    minimum_gap: float | None
    minimum_ttc: float | None
    critical_ttc: bool
    conflict: bool
    delta_v_a: float
    av_control_effort: float
    hv_control_effort: float
    prediction_error_any: bool
    prediction_opportunity: bool
    terminal_true_state_probability: float
    terminal_entropy: float
    terminal_belief_epoch: int
    update_opportunities: int
    decision_count: int
    trajectory_step_count: int
    run_status: str


def compute_run_outcomes(
    trace: RunTrace,
    config: Mapping[str, Any],
) -> RunOutcome:
    """Compute all primary run-level outcomes from the realised trace."""

    if not trace.decisions:
        raise ValueError("A run trace must contain at least one executed decision")
    if not trace.trajectory:
        raise ValueError("A run trace must contain a realised trajectory")

    exposure_points = [point for point in trace.trajectory if point.exposure]
    exposure_present = bool(exposure_points)
    initiation_time = exposure_points[0].time if exposure_points else None
    transition = float(config["timing"]["lateral_transition_s"])
    completion_time = None if initiation_time is None else initiation_time + transition
    merge_completed = completion_time is not None and any(
        point.phase == 2 and point.time >= completion_time - 1e-12
        for point in trace.trajectory
    )
    final_deferral = not exposure_present and trace.terminal_status == "final_deferral"
    minimum_margin = (
        min(point.margin for point in exposure_points) if exposure_points else None
    )
    minimum_gap = min(point.gap for point in exposure_points) if exposure_points else None
    margin_violation = minimum_margin is not None and minimum_margin < 0.0
    conflict = any(point.gap <= 0.0 for point in exposure_points)

    closing_points = [
        point
        for point in exposure_points
        if point.gap > 0.0 and point.relative_closing_speed > 0.0
    ]
    ttc_values = [point.ttc for point in closing_points if point.ttc is not None]
    closing_exposure = bool(ttc_values)
    minimum_ttc = min(ttc_values) if ttc_values else None
    critical_ttc = (
        minimum_ttc is not None
        and minimum_ttc < float(config["outcomes"]["ttc_threshold_s"])
    )

    dt = float(config["timing"]["integration_step_s"])
    av_control_effort = math.fsum(
        point.av_effective_acceleration * point.av_effective_acceleration * dt
        for point in trace.trajectory
        if point.av_effective_acceleration is not None
    )
    hv_control_effort = math.fsum(
        point.hv_effective_acceleration * point.hv_effective_acceleration * dt
        for point in trace.trajectory
        if point.hv_effective_acceleration is not None
    )
    terminal_state = trace.trajectory[-1].state
    final_decision = trace.decisions[-1]
    temporary_wait_count = sum(
        decision.selected_action is AvAction.WAIT for decision in trace.decisions
    )
    return RunOutcome(
        final_av_action=final_decision.selected_action,
        final_trigger_time=initiation_time,
        realised_hv_response=final_decision.realised_hv_response,
        merge_initiated=exposure_present,
        merge_completed=merge_completed,
        final_deferral=final_deferral,
        temporary_wait_count=temporary_wait_count,
        initiation_time=initiation_time,
        completion_time=completion_time if merge_completed else None,
        waiting_time=initiation_time,
        evaluation_end_time=trace.trajectory[-1].time,
        exposure_present=exposure_present,
        closing_exposure=closing_exposure,
        minimum_margin=minimum_margin,
        margin_violation=margin_violation,
        minimum_gap=minimum_gap,
        minimum_ttc=minimum_ttc,
        critical_ttc=critical_ttc,
        conflict=conflict,
        delta_v_a=terminal_state.av.speed - trace.initial_state.av.speed,
        av_control_effort=av_control_effort,
        hv_control_effort=hv_control_effort,
        prediction_error_any=any(
            decision.prediction_error for decision in trace.decisions
        ),
        prediction_opportunity=bool(trace.decisions),
        terminal_true_state_probability=trace.terminal_belief.probability(
            trace.true_latent_state.state_id
        ),
        terminal_entropy=belief_entropy(trace.terminal_belief),
        terminal_belief_epoch=trace.terminal_belief_epoch,
        update_opportunities=sum(
            record.update_opportunity for record in trace.belief_records
        ),
        decision_count=len(trace.decisions),
        trajectory_step_count=len(trace.trajectory),
        run_status=trace.terminal_status,
    )

