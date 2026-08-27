"""Shared execution kernel for CI, OL, FB, and BU information conditions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from .beliefs import (
    BeliefObservationAudit,
    BeliefRecord,
    BeliefState,
    initial_belief,
    modal_hv_response,
    point_mass_belief,
    update_belief,
)
from .models import JointState, LatentState, Scenario
from .policies import AvAction, HvAction, instantiate_a3
from .robustness import execution_config, perturb_interval_observation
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


def _interval_mean(values: tuple[float, ...]) -> float:
    if not values:
        raise RuntimeError("Observation interval contains no effective HV acceleration")
    return math.fsum(values) / len(values)


def _predicted_interval_accelerations(
    candidate: CandidateEvaluation,
    start: float,
    end: float,
) -> dict[str, tuple[float, ...]]:
    """Return the full per-state predicted integration-sample sequences."""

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


def _actual_rollout(
    *,
    candidate: CandidateEvaluation,
    realised_action: HvAction,
    true_latent_state: LatentState,
    current_state: JointState,
    initial_state: JointState,
    config: Mapping[str, Any],
):
    """Execute the selected command under the declared true execution model."""
    actual_config = execution_config(config)
    if actual_config is config or actual_config == config:
        return _evaluation_for_state(candidate, true_latent_state.state_id).best_rollout
    return rollout_candidate(
        plan=candidate.plan,
        hv_action=realised_action,
        latent_state=true_latent_state,
        current_state=current_state,
        initial_state=initial_state,
        config=actual_config,
    )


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

    actual_config = execution_config(config)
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
            config=actual_config,
        )
        trajectory = realised_rollout.trajectory
        terminal_status = "final_deferral"
        merge_initiated = False
    else:
        realised_rollout = _actual_rollout(
            candidate=selected,
            realised_action=realised,
            true_latent_state=true_latent_state,
            current_state=initial_state,
            initial_state=initial_state,
            config=config,
        )
        trajectory = realised_rollout.trajectory
        terminal_status = (
            "conflict" if realised_rollout.conflict else
            "completed" if realised_rollout.merge_completed else
            realised_rollout.terminal_status
        )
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
        prediction_error=predicted != realised,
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
    pending_audit: BeliefObservationAudit | None = None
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
            if condition == "BU":
                runtime = config.get("_sensitivity_runtime", {})
                observation_mode = str(
                    runtime.get("observation_likelihood_mode", "baseline_sequence_sse")
                )
                if observation_mode == "interval_mean":
                    assert pending_audit is not None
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
                observation_audit=pending_audit,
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
        actual_rollout = _actual_rollout(
            candidate=selected,
            realised_action=realised,
            true_latent_state=true_latent_state,
            current_state=decision_state,
            initial_state=initial_state,
            config=config,
        )
        next_boundary = (epoch + 1) * decision_dt
        commit = selected.action is AvAction.IMMEDIATE or (
            selected.action is AvAction.ACCELERATE
            and selected.trigger_time is not None
            and selected.trigger_time <= next_boundary + 1e-12
        )

        if commit:
            trajectory.extend(actual_rollout.trajectory)
            terminal_status = (
                "conflict" if actual_rollout.conflict else
                "completed" if actual_rollout.merge_completed else
                actual_rollout.terminal_status
            )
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
                for point in actual_rollout.trajectory
                if point.time < next_boundary - 1e-12
            )
            trajectory.extend(interval_points)
            boundary_point = _point_at_time(
                actual_rollout.trajectory, next_boundary
            )
            current_state = boundary_point.state
            true_interval_values = tuple(
                float(point.hv_effective_acceleration)
                for point in actual_rollout.trajectory
                if epoch * decision_dt - 1e-12 <= point.time < next_boundary - 1e-12
                and point.hv_effective_acceleration is not None
            )
            pending_predictions = _predicted_interval_accelerations(
                selected, epoch * decision_dt, next_boundary
            )
            expected_observations = round(
                decision_dt / float(config["timing"]["integration_step_s"])
            )
            if len(true_interval_values) != expected_observations or any(
                len(values) != expected_observations
                for values in pending_predictions.values()
            ):
                raise RuntimeError("Observation interval does not match the decision grid")
            runtime = config.get("_sensitivity_runtime", {})
            sigma = float(runtime.get("observation_noise_std_mps2", 0.0))
            observation_mode = str(
                runtime.get("observation_likelihood_mode", "baseline_sequence_sse")
            )
            if condition == "BU" and observation_mode == "interval_mean":
                # Matched observation-noise model: one interval-level mean
                # acceleration and zero or one Gaussian draw per interval.
                true_interval_mean = _interval_mean(true_interval_values)
                pending_observed = perturb_interval_observation(
                    true_interval_values,
                    config=config,
                    scenario_id=scenario.scenario_id,
                    av_profile=av_profile,
                    true_hv_profile=true_latent_state.hv_profile,
                    true_delay=true_latent_state.nominal_delay,
                    observation_interval=epoch + 1,
                )
                pending_predictions = {
                    state_id: (_interval_mean(values),)
                    for state_id, values in pending_predictions.items()
                }
                pending_audit = BeliefObservationAudit(
                    interval_start=epoch * decision_dt,
                    interval_end=next_boundary,
                    true_interval_mean=true_interval_mean,
                    predicted_interval_accelerations={
                        state_id: values[0]
                        for state_id, values in pending_predictions.items()
                    },
                    observed_interval_acceleration=pending_observed[0],
                    noise_draw=pending_observed[0] - true_interval_mean,
                    sigma=sigma,
                    mismatch_type=str(
                        config.get("_sensitivity_runtime", {}).get(
                            "execution_mismatch_type",
                            "execution_model_mismatch"
                            if bool(config.get("_execution_model_active", False))
                            else "none",
                        )
                    ),
                )
            else:
                # Baseline-compatible sequence-SSE mode and CI/FB keep the
                # full integration-sample sequence. No scalar audit is needed.
                pending_observed = true_interval_values
                pending_audit = None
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
                prediction_error=predicted != realised,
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
                    observation_audit=pending_audit,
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
    conditions: tuple[str, ...] = ("CI", "OL", "FB", "BU"),
) -> tuple[RunTrace, ...]:
    """Run selected conditions while sharing only the common incomplete k=0 solve."""

    order = tuple(config["experiment"]["information_condition_order"])
    requested = tuple(name for name in order if name in set(conditions))
    unknown = set(conditions) - set(order)
    if unknown:
        raise ValueError(f"Unsupported information conditions: {sorted(unknown)}")
    if not requested:
        return ()
    initial_solution = None
    if any(name in requested for name in ("OL", "FB", "BU")):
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
        for condition in requested:
            if condition == "CI":
                traces.append(run_ci(scenario, av_profile, true_state, config))
            elif condition == "OL":
                traces.append(_run_open_loop(
                    scenario, av_profile, true_state, config, initial_solution
                ))
            elif condition in {"FB", "BU"}:
                traces.append(_run_feedback_condition(
                    scenario, av_profile, true_state, condition, config, initial_solution
                ))
    return tuple(traces)
