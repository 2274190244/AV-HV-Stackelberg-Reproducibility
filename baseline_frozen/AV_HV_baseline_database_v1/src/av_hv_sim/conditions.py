"""Shared execution kernel for CI, OL, FB, and BU information conditions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from .beliefs import (
    BeliefRecord,
    BeliefState,
    initial_belief,
    modal_hv_response,
    point_mass_belief,
    update_belief,
)
from .models import JointState, LatentState, Scenario
from .policies import AvAction, HvAction, instantiate_a3
from .solver import (
    CandidateEvaluation,
    DecisionSolution,
    FollowerEvaluation,
    TrajectoryPoint,
    rollout_candidate,
    solve_epoch,
)


@dataclass(frozen=True, slots=True)
class RunKey:
    run_id: str
    scenario_id: str
    av_profile: str
    true_latent_state_id: str
    information_condition: str


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    epoch: int
    time: float
    physical_state: JointState
    belief: BeliefState
    belief_updated: bool
    update_opportunity: bool
    solution: DecisionSolution
    selected_action: AvAction
    selected_trigger_time: float | None
    predicted_hv_response: HvAction
    realised_hv_response: HvAction
    prediction_error: bool
    merge_initiated: bool
    execution_end_time: float
    execution_status: str


@dataclass(frozen=True, slots=True)
class RunTrace:
    key: RunKey
    true_latent_state: LatentState
    initial_state: JointState
    decisions: tuple[DecisionRecord, ...]
    belief_records: tuple[BeliefRecord, ...]
    trajectory: tuple[TrajectoryPoint, ...]
    terminal_belief: BeliefState
    terminal_belief_epoch: int
    terminal_status: str


def _make_run_key(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    condition: str,
    config: Mapping[str, Any],
) -> RunKey:
    run_id = config["experiment"]["run_id_template"].format(
        scenario_id=scenario.scenario_id,
        av_profile=av_profile,
        true_latent_state_id=true_latent_state.state_id,
        information_condition=condition,
    )
    return RunKey(
        run_id=run_id,
        scenario_id=scenario.scenario_id,
        av_profile=av_profile,
        true_latent_state_id=true_latent_state.state_id,
        information_condition=condition,
    )


def _evaluation_for_state(
    candidate: CandidateEvaluation, state_id: str
) -> FollowerEvaluation:
    for evaluation in candidate.state_evaluations:
        if evaluation.latent_state.state_id == state_id:
            return evaluation
    raise ValueError(f"Selected candidate lacks true-state evaluation for {state_id}")


def _response_map(candidate: CandidateEvaluation) -> dict[str, HvAction]:
    return {
        evaluation.latent_state.state_id: evaluation.best_response
        for evaluation in candidate.state_evaluations
    }


def _interval_accelerations(
    evaluation: FollowerEvaluation,
    start: float,
    end: float,
) -> tuple[float, ...]:
    values = tuple(
        float(point.hv_effective_acceleration)
        for point in evaluation.best_rollout.trajectory
        if start - 1e-12 <= point.time < end - 1e-12
        and point.hv_effective_acceleration is not None
    )
    return values


def _predicted_interval_accelerations(
    candidate: CandidateEvaluation,
    start: float,
    end: float,
) -> dict[str, tuple[float, ...]]:
    return {
        evaluation.latent_state.state_id: _interval_accelerations(
            evaluation, start, end
        )
        for evaluation in candidate.state_evaluations
    }


def _point_at_time(points: tuple[TrajectoryPoint, ...], time: float) -> TrajectoryPoint:
    for point in points:
        if math.isclose(point.time, time, rel_tol=0.0, abs_tol=1e-10):
            return point
    raise ValueError(f"Candidate rollout does not contain required boundary time {time}")


def _terminalise(point: TrajectoryPoint) -> TrajectoryPoint:
    return replace(
        point,
        av_requested_acceleration=None,
        av_effective_acceleration=None,
        hv_requested_acceleration=None,
        hv_effective_acceleration=None,
    )


def _terminal_status_from_rollout(evaluation: FollowerEvaluation) -> str:
    rollout = evaluation.best_rollout
    if rollout.conflict:
        return "conflict"
    if rollout.merge_completed:
        return "completed"
    return rollout.terminal_status


def _run_open_loop(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
    initial_solution: DecisionSolution | None = None,
) -> RunTrace:
    condition = "OL"
    key = _make_run_key(scenario, av_profile, true_latent_state, condition, config)
    initial_state = scenario.initial_state
    belief = initial_belief(config)
    solution = initial_solution or solve_epoch(
        current_state=initial_state,
        initial_state=initial_state,
        decision_epoch=0,
        av_profile=av_profile,
        belief=belief.as_dict(),
        config=config,
    )
    selected = solution.selected
    true_evaluation = _evaluation_for_state(selected, true_latent_state.state_id)
    predicted = modal_hv_response(belief, _response_map(selected), config)
    realised = true_evaluation.best_response

    if selected.action is AvAction.WAIT:
        realised_plan = instantiate_a3(
            current_time=0.0,
            evaluation_horizon=float(config["timing"]["waiting_horizon_s"]),
            config=config,
        )
        realised_rollout = rollout_candidate(
            plan=realised_plan,
            hv_action=realised,
            latent_state=true_latent_state,
            current_state=initial_state,
            initial_state=initial_state,
            config=config,
        )
        trajectory = realised_rollout.trajectory
        terminal_status = "final_deferral"
        merge_initiated = False
    else:
        realised_rollout = true_evaluation.best_rollout
        trajectory = realised_rollout.trajectory
        terminal_status = _terminal_status_from_rollout(true_evaluation)
        merge_initiated = True

    decision = DecisionRecord(
        epoch=0,
        time=0.0,
        physical_state=initial_state,
        belief=belief,
        belief_updated=False,
        update_opportunity=False,
        solution=solution,
        selected_action=selected.action,
        selected_trigger_time=selected.trigger_time,
        predicted_hv_response=predicted,
        realised_hv_response=realised,
        prediction_error=predicted is not realised,
        merge_initiated=merge_initiated,
        execution_end_time=trajectory[-1].time,
        execution_status="open_loop_frozen",
    )
    belief_record = BeliefRecord(
        epoch=0,
        prior=belief,
        log_likelihoods=None,
        posterior=belief,
        update_opportunity=False,
        terminal_only=False,
    )
    return RunTrace(
        key=key,
        true_latent_state=true_latent_state,
        initial_state=initial_state,
        decisions=(decision,),
        belief_records=(belief_record,),
        trajectory=trajectory,
        terminal_belief=belief,
        terminal_belief_epoch=0,
        terminal_status=terminal_status,
    )


def _run_feedback_condition(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    condition: str,
    config: Mapping[str, Any],
    initial_solution: DecisionSolution | None = None,
) -> RunTrace:
    key = _make_run_key(scenario, av_profile, true_latent_state, condition, config)
    initial_state = scenario.initial_state
    current_state = initial_state
    if condition == "CI":
        belief = point_mass_belief(true_latent_state.state_id, config)
    elif condition in {"FB", "BU"}:
        belief = initial_belief(config)
    else:
        raise ValueError(f"Unsupported feedback condition: {condition}")

    decisions: list[DecisionRecord] = []
    belief_records: list[BeliefRecord] = []
    trajectory: list[TrajectoryPoint] = []
    pending_observed: tuple[float, ...] | None = None
    pending_predictions: dict[str, tuple[float, ...]] | None = None
    terminal_status = ""
    terminal_belief_epoch = 0

    executable_epochs = config["timing"]["executable_decision_epochs"]
    decision_dt = float(config["timing"]["decision_interval_s"])
    terminal_epoch = int(config["timing"]["terminal_belief_epoch"])

    for epoch in executable_epochs:
        belief_updated = False
        if epoch == 0:
            record = BeliefRecord(
                epoch=0,
                prior=belief,
                log_likelihoods=None,
                posterior=belief,
                update_opportunity=False,
                terminal_only=False,
            )
        else:
            assert pending_observed is not None
            assert pending_predictions is not None
            prior = belief
            if condition == "BU":
                belief, log_likelihood = update_belief(
                    prior=prior,
                    observed=pending_observed,
                    predicted_by_state=pending_predictions,
                    config=config,
                    epoch=epoch,
                )
                belief_updated = True
            else:
                belief = prior.with_probabilities(prior.as_dict(), epoch=epoch)
                log_likelihood = None
            record = BeliefRecord(
                epoch=epoch,
                prior=prior,
                log_likelihoods=log_likelihood,
                posterior=belief,
                update_opportunity=True,
                terminal_only=False,
            )
        belief_records.append(record)

        decision_state = current_state
        if epoch == 0 and initial_solution is not None:
            solution = initial_solution
        else:
            solution = solve_epoch(
                current_state=decision_state,
                initial_state=initial_state,
                decision_epoch=epoch,
                av_profile=av_profile,
                belief=belief.as_dict(),
                config=config,
            )
        selected = solution.selected
        true_evaluation = _evaluation_for_state(selected, true_latent_state.state_id)
        responses = _response_map(selected)
        predicted = modal_hv_response(belief, responses, config)
        realised = true_evaluation.best_response
        next_boundary = (epoch + 1) * decision_dt
        commit = selected.action is AvAction.IMMEDIATE or (
            selected.action is AvAction.ACCELERATE
            and selected.trigger_time is not None
            and selected.trigger_time <= next_boundary + 1e-12
        )

        if commit:
            trajectory.extend(true_evaluation.best_rollout.trajectory)
            terminal_status = _terminal_status_from_rollout(true_evaluation)
            execution_end = trajectory[-1].time
            execution_status = (
                "committed_immediate"
                if selected.action is AvAction.IMMEDIATE
                else "committed_at_trigger"
            )
            update_opportunity = False
        else:
            interval_points = tuple(
                point
                for point in true_evaluation.best_rollout.trajectory
                if point.time < next_boundary - 1e-12
            )
            trajectory.extend(interval_points)
            boundary_point = _point_at_time(
                true_evaluation.best_rollout.trajectory, next_boundary
            )
            current_state = boundary_point.state
            pending_observed = _interval_accelerations(
                true_evaluation, epoch * decision_dt, next_boundary
            )
            pending_predictions = _predicted_interval_accelerations(
                selected, epoch * decision_dt, next_boundary
            )
            expected_observations = round(
                decision_dt / float(config["timing"]["integration_step_s"])
            )
            if len(pending_observed) != expected_observations or any(
                len(values) != expected_observations
                for values in pending_predictions.values()
            ):
                raise RuntimeError("Observation interval does not match the decision grid")
            execution_end = next_boundary
            update_opportunity = True
            execution_status = "terminal_wait" if epoch == executable_epochs[-1] else "replan"

        decisions.append(
            DecisionRecord(
                epoch=epoch,
                time=epoch * decision_dt,
                physical_state=decision_state,
                belief=belief,
                belief_updated=belief_updated,
                update_opportunity=update_opportunity,
                solution=solution,
                selected_action=selected.action,
                selected_trigger_time=selected.trigger_time,
                predicted_hv_response=predicted,
                realised_hv_response=realised,
                prediction_error=predicted is not realised,
                merge_initiated=commit,
                execution_end_time=execution_end,
                execution_status=execution_status,
            )
        )

        if commit:
            terminal_belief_epoch = epoch
            break

        if epoch == executable_epochs[-1]:
            trajectory.append(_terminalise(boundary_point))
            prior = belief
            if condition == "BU":
                terminal_belief, log_likelihood = update_belief(
                    prior=prior,
                    observed=pending_observed,
                    predicted_by_state=pending_predictions,
                    config=config,
                    epoch=terminal_epoch,
                )
            else:
                terminal_belief = prior.with_probabilities(
                    prior.as_dict(), epoch=terminal_epoch
                )
                log_likelihood = None
            belief_records.append(
                BeliefRecord(
                    epoch=terminal_epoch,
                    prior=prior,
                    log_likelihoods=log_likelihood,
                    posterior=terminal_belief,
                    update_opportunity=True,
                    terminal_only=True,
                )
            )
            belief = terminal_belief
            terminal_belief_epoch = terminal_epoch
            terminal_status = "final_deferral"
            break

    if not terminal_status:
        raise RuntimeError("Condition execution ended without a terminal status")
    return RunTrace(
        key=key,
        true_latent_state=true_latent_state,
        initial_state=initial_state,
        decisions=tuple(decisions),
        belief_records=tuple(belief_records),
        trajectory=tuple(trajectory),
        terminal_belief=belief,
        terminal_belief_epoch=terminal_belief_epoch,
        terminal_status=terminal_status,
    )


def run_ci(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
) -> RunTrace:
    return _run_feedback_condition(
        scenario, av_profile, true_latent_state, "CI", config
    )


def run_ol(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
) -> RunTrace:
    return _run_open_loop(scenario, av_profile, true_latent_state, config)


def run_fb(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
) -> RunTrace:
    return _run_feedback_condition(
        scenario, av_profile, true_latent_state, "FB", config
    )


def run_bu(
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
) -> RunTrace:
    return _run_feedback_condition(
        scenario, av_profile, true_latent_state, "BU", config
    )


def run_matched_cell(
    *,
    scenario: Scenario,
    av_profile: str,
    true_latent_state: LatentState,
    config: Mapping[str, Any],
) -> dict[str, RunTrace]:
    prior = initial_belief(config)
    initial_solution = solve_epoch(
        current_state=scenario.initial_state,
        initial_state=scenario.initial_state,
        decision_epoch=0,
        av_profile=av_profile,
        belief=prior.as_dict(),
        config=config,
    )
    return {
        "CI": run_ci(scenario, av_profile, true_latent_state, config),
        "OL": _run_open_loop(
            scenario, av_profile, true_latent_state, config, initial_solution
        ),
        "FB": _run_feedback_condition(
            scenario, av_profile, true_latent_state, "FB", config, initial_solution
        ),
        "BU": _run_feedback_condition(
            scenario, av_profile, true_latent_state, "BU", config, initial_solution
        ),
    }


def run_scenario_profile_block(
    *,
    scenario: Scenario,
    av_profile: str,
    true_latent_states: tuple[LatentState, ...],
    config: Mapping[str, Any],
) -> tuple[RunTrace, ...]:
    """Run all true states while sharing only the common incomplete k=0 solve."""

    prior = initial_belief(config)
    initial_solution = solve_epoch(
        current_state=scenario.initial_state,
        initial_state=scenario.initial_state,
        decision_epoch=0,
        av_profile=av_profile,
        belief=prior.as_dict(),
        config=config,
    )
    traces: list[RunTrace] = []
    for true_state in true_latent_states:
        traces.extend(
            [
                run_ci(scenario, av_profile, true_state, config),
                _run_open_loop(
                    scenario, av_profile, true_state, config, initial_solution
                ),
                _run_feedback_condition(
                    scenario, av_profile, true_state, "FB", config, initial_solution
                ),
                _run_feedback_condition(
                    scenario, av_profile, true_state, "BU", config, initial_solution
                ),
            ]
        )
    return tuple(traces)
