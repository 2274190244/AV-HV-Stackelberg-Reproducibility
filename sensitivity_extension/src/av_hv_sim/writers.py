"""Deterministic streaming writers for the relational CSV database."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .beliefs import belief_entropy
from .conditions import DecisionRecord, RunTrace
from .dynamics import closing_speed, implemented_delay, rear_gap, required_gap, safety_margin
from .identity import sha256_file
from .models import Scenario
from .outcomes import compute_run_outcomes
from .policies import AvAction
from .utilities import av_utility


@dataclass(frozen=True, slots=True)
class TableStatistics:
    filename: str
    row_count: int
    byte_size: int
    content_sha256: str
    file_sha256: str


class _CanonicalCsvStream:
    def __init__(
        self,
        path: Path,
        columns: Sequence[str],
        compression: str,
        serialization: Mapping[str, Any],
    ) -> None:
        self.path = path
        self.columns = tuple(columns)
        self.compression = compression
        self.serialization = serialization
        self.temporary_path = path.with_name(path.name + ".tmp")
        self._raw = None
        self._stream = None
        self._content_hash = hashlib.sha256()
        self.row_count = 0

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_path.unlink(missing_ok=True)
        self._raw = self.temporary_path.open("wb")
        if self.compression == "gzip":
            gzip_config = self.serialization["gzip"]
            self._stream = gzip.GzipFile(
                filename=gzip_config["original_filename"],
                mode="wb",
                fileobj=self._raw,
                compresslevel=int(gzip_config["compresslevel"]),
                mtime=int(gzip_config["mtime"]),
            )
        elif self.compression == "none":
            self._stream = self._raw
        else:
            raise ValueError(f"Unsupported table compression: {self.compression}")
        self._write_payload(_csv_row(self.columns))

    def write(self, row: Mapping[str, Any]) -> None:
        if self._stream is None:
            raise RuntimeError("CSV stream is not open")
        missing = [column for column in self.columns if column not in row]
        extra = [column for column in row if column not in self.columns]
        if missing or extra:
            raise ValueError(f"CSV row contract mismatch; missing={missing}, extra={extra}")
        formatted = [
            _format_csv_value(row[column], self.serialization["float_format"])
            for column in self.columns
        ]
        self._write_payload(_csv_row(formatted))
        self.row_count += 1

    def _write_payload(self, payload: bytes) -> None:
        assert self._stream is not None
        self._content_hash.update(payload)
        self._stream.write(payload)

    def close(self) -> TableStatistics:
        if self._stream is None or self._raw is None:
            raise RuntimeError("CSV stream is not open")
        if self.compression == "gzip":
            self._stream.close()
            self._raw.close()
        else:
            self._raw.close()
        os.replace(self.temporary_path, self.path)
        self._stream = None
        self._raw = None
        return TableStatistics(
            filename=self.path.name,
            row_count=self.row_count,
            byte_size=self.path.stat().st_size,
            content_sha256=self._content_hash.hexdigest(),
            file_sha256=sha256_file(self.path),
        )

    def abort(self) -> None:
        if self._stream is not None and self.compression == "gzip":
            self._stream.close()
        if self._raw is not None and not self._raw.closed:
            self._raw.close()
        self.temporary_path.unlink(missing_ok=True)
        self._stream = None
        self._raw = None


def _csv_row(values: Sequence[Any]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=",", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(values)
    return buffer.getvalue().encode("utf-8")


def _format_csv_value(value: Any, float_format: str) -> str | int:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite floating-point values cannot be written to CSV")
        return format(value, float_format)
    if isinstance(value, int):
        return value
    return str(value)


class DatabaseWriters:
    """Open all six data tables and stream canonical rows atomically."""

    DATA_TABLES = (
        "scenarios",
        "game_instances",
        "decisions",
        "beliefs",
        "trajectories",
        "policy_pairs",
    )

    def __init__(self, output_directory: Path, config: Mapping[str, Any]) -> None:
        self.output_directory = Path(output_directory)
        self.config = config
        self._streams: dict[str, _CanonicalCsvStream] = {}
        self.statistics: dict[str, TableStatistics] = {}

    def __enter__(self) -> "DatabaseWriters":
        for table_name in self.DATA_TABLES:
            spec = self.config["output_tables"][table_name]
            stream = _CanonicalCsvStream(
                path=self.output_directory / spec["filename"],
                columns=spec["columns"],
                compression=spec["compression"],
                serialization=self.config["serialization"],
            )
            stream.open()
            self._streams[table_name] = stream
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None:
            for stream in self._streams.values():
                stream.abort()
            return False
        for table_name in self.DATA_TABLES:
            self.statistics[table_name] = self._streams[table_name].close()
        return False

    def write_scenario(self, scenario: Scenario) -> None:
        self._streams["scenarios"].write(_scenario_row(scenario))

    def write_trace(self, trace: RunTrace) -> None:
        self._streams["game_instances"].write(
            _game_instance_row(trace, self.config)
        )
        for row in _decision_rows(trace, self.config):
            self._streams["decisions"].write(row)
        for row in _belief_rows(trace, self.config):
            self._streams["beliefs"].write(row)
        for row in _trajectory_rows(trace, self.config):
            self._streams["trajectories"].write(row)
        for row in _policy_pair_rows(trace, self.config):
            self._streams["policy_pairs"].write(row)


def _scenario_row(scenario: Scenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "scenario_bank_id": scenario.scenario_bank_id,
        "design_variant": scenario.design_variant,
        "master_seed": scenario.master_seed,
        "lhs_row_index": scenario.lhs_row_index,
        "lhs_u_v_a": scenario.lhs_unit[0],
        "lhs_u_closing_speed": scenario.lhs_unit[1],
        "lhs_u_safety_margin": scenario.lhs_unit[2],
        "v_a_initial_mps": scenario.v_a0,
        "closing_speed_initial_mps": scenario.closing_speed0,
        "safety_margin_initial_m": scenario.margin0,
        "v_h_initial_mps": scenario.v_h0,
        "required_gap_initial_m": scenario.required_gap0,
        "rear_gap_initial_m": scenario.gap0,
        "x_h_initial_m": scenario.x_h0,
        "x_a_initial_m": scenario.x_a0,
        "vehicle_length_m": scenario.vehicle_length,
    }


def _game_instance_row(trace: RunTrace, config: Mapping[str, Any]) -> dict[str, Any]:
    outcome = compute_run_outcomes(trace, config)
    return {
        "run_id": trace.key.run_id,
        "scenario_id": trace.key.scenario_id,
        "av_profile": trace.key.av_profile,
        "true_hv_profile": trace.true_latent_state.hv_profile,
        "true_delay_nominal_s": trace.true_latent_state.nominal_delay,
        "true_delay_implemented_s": implemented_delay(
            trace.true_latent_state.nominal_delay,
            float(config["timing"]["integration_step_s"]),
        ),
        "true_latent_state_id": trace.true_latent_state.state_id,
        "information_condition": trace.key.information_condition,
        "master_seed": int(config["master_seed"]),
        "final_av_action": outcome.final_av_action.value,
        "final_trigger_time_s": outcome.final_trigger_time,
        "realised_hv_response": outcome.realised_hv_response.value,
        "merge_initiated": outcome.merge_initiated,
        "merge_completed": outcome.merge_completed,
        "final_deferral": outcome.final_deferral,
        "temporary_wait_count": outcome.temporary_wait_count,
        "initiation_time_s": outcome.initiation_time,
        "completion_time_s": outcome.completion_time,
        "waiting_time_s": outcome.waiting_time,
        "evaluation_end_time_s": outcome.evaluation_end_time,
        "exposure_present": outcome.exposure_present,
        "closing_exposure": outcome.closing_exposure,
        "min_margin_m": outcome.minimum_margin,
        "margin_violation": outcome.margin_violation,
        "min_gap_m": outcome.minimum_gap,
        "min_ttc_s": outcome.minimum_ttc,
        "critical_ttc": outcome.critical_ttc,
        "conflict": outcome.conflict,
        "delta_v_a_mps": outcome.delta_v_a,
        "av_control_effort_m2_s3": outcome.av_control_effort,
        "hv_control_effort_m2_s3": outcome.hv_control_effort,
        "prediction_error_any": outcome.prediction_error_any,
        "prediction_opportunity": outcome.prediction_opportunity,
        "terminal_true_state_probability": outcome.terminal_true_state_probability,
        "terminal_entropy_nats": outcome.terminal_entropy,
        "terminal_belief_epoch": outcome.terminal_belief_epoch,
        "update_opportunities": outcome.update_opportunities,
        "decision_count": outcome.decision_count,
        "trajectory_step_count": outcome.trajectory_step_count,
        "run_status": outcome.run_status,
    }


def _belief_id(run_id: str, epoch: int, config: Mapping[str, Any]) -> str:
    return config["experiment"]["belief_id_template"].format(
        run_id=run_id, epoch=epoch
    )


def _decision_rows(
    trace: RunTrace, config: Mapping[str, Any]
) -> Iterable[dict[str, Any]]:
    model = config["model"]
    for decision in trace.decisions:
        state = decision.physical_state
        gap = rear_gap(state.av, state.hv, float(model["vehicle_length_m"]))
        requirement = required_gap(
            state.hv,
            float(model["standstill_spacing_m"]),
            float(model["rear_time_headway_s"]),
        )
        yield {
            "run_id": trace.key.run_id,
            "decision_epoch": decision.epoch,
            "decision_time_s": decision.time,
            "information_condition": trace.key.information_condition,
            "x_a_m": state.av.position,
            "v_a_mps": state.av.speed,
            "x_h_m": state.hv.position,
            "v_h_mps": state.hv.speed,
            "rear_gap_m": gap,
            "closing_speed_mps": closing_speed(state.av, state.hv),
            "required_gap_m": requirement,
            "safety_margin_m": safety_margin(gap, requirement),
            "belief_id": _belief_id(trace.key.run_id, decision.epoch, config),
            "belief_updated": decision.belief_updated,
            "update_opportunity": decision.update_opportunity,
            "feasible_actions": "|".join(
                candidate.action.value
                for candidate in decision.solution.executable_candidates
            ),
            "selected_av_action": decision.selected_action.value,
            "selected_trigger_time_s": decision.selected_trigger_time,
            "posterior_safe_probability": decision.solution.selected.posterior_safe_probability,
            "selected_expected_utility": decision.solution.selected.expected_av_utility,
            "predicted_hv_response": decision.predicted_hv_response.value,
            "realised_hv_response": decision.realised_hv_response.value,
            "prediction_error": decision.prediction_error,
            "merge_initiated": decision.merge_initiated,
            "execution_end_time_s": decision.execution_end_time,
            "execution_status": decision.execution_status,
        }


def _belief_rows(
    trace: RunTrace, config: Mapping[str, Any]
) -> Iterable[dict[str, Any]]:
    latent = {state["state_id"]: state for state in config["latent_states"]}
    decisions = {decision.epoch: decision for decision in trace.decisions}
    dt = float(config["timing"]["integration_step_s"])
    decision_dt = float(config["timing"]["decision_interval_s"])
    for record in trace.belief_records:
        decision = decisions.get(record.epoch)
        response_by_state: dict[str, str] = {}
        selected_safe_probability = None
        modal_response = None
        if decision is not None:
            response_by_state = {
                evaluation.latent_state.state_id: evaluation.best_response.value
                for evaluation in decision.solution.selected.state_evaluations
            }
            selected_safe_probability = (
                decision.solution.selected.posterior_safe_probability
            )
            modal_response = decision.predicted_hv_response.value
        prior = record.prior.as_dict()
        posterior = record.posterior.as_dict()
        audit = record.observation_audit
        entropy = belief_entropy(record.posterior)
        modal_probability = max(record.posterior.probabilities)
        for state_id in record.posterior.state_order:
            state = latent[state_id]
            yield {
                "run_id": trace.key.run_id,
                "decision_epoch": record.epoch,
                "decision_time_s": record.epoch * decision_dt,
                "latent_state_id": state_id,
                "hv_profile": state["hv_profile"],
                "delay_nominal_s": state["nominal_delay_s"],
                "delay_implemented_s": implemented_delay(
                    float(state["nominal_delay_s"]), dt
                ),
                "prior_probability": prior[state_id],
                "log_likelihood": (
                    None
                    if record.log_likelihoods is None
                    else record.log_likelihoods[state_id]
                ),
                "posterior_probability": posterior[state_id],
                "true_state": state_id == trace.true_latent_state.state_id,
                "posterior_safe_probability_selected": selected_safe_probability,
                "predicted_hv_response": response_by_state.get(state_id),
                "modal_hv_response": modal_response,
                "observation_interval_start_s": (
                    None if audit is None else audit.interval_start
                ),
                "observation_interval_end_s": (
                    None if audit is None else audit.interval_end
                ),
                "true_interval_mean_mps2": (
                    None if audit is None else audit.true_interval_mean
                ),
                "predicted_interval_acceleration_mps2": (
                    None
                    if audit is None
                    else audit.predicted_interval_accelerations[state_id]
                ),
                "observed_interval_acceleration_mps2": (
                    None if audit is None else audit.observed_interval_acceleration
                ),
                "noise_draw_mps2": None if audit is None else audit.noise_draw,
                "observation_noise_sigma_mps2": None if audit is None else audit.sigma,
                "mismatch_type": None if audit is None else audit.mismatch_type,
                "posterior_entropy_nats": entropy,
                "modal_state_indicator": math.isclose(
                    posterior[state_id], modal_probability, rel_tol=0.0, abs_tol=1e-15
                ),
                "update_opportunity": record.update_opportunity,
                "terminal_only": record.terminal_only,
                "belief_id": _belief_id(trace.key.run_id, record.epoch, config),
            }


def _trajectory_rows(
    trace: RunTrace, config: Mapping[str, Any]
) -> Iterable[dict[str, Any]]:
    for step_index, point in enumerate(trace.trajectory):
        eligible = [
            decision.epoch
            for decision in trace.decisions
            if decision.time <= point.time + 1e-12
        ]
        epoch = max(eligible)
        yield {
            "run_id": trace.key.run_id,
            "step_index": step_index,
            "time_s": point.time,
            "decision_epoch": epoch,
            "phase": point.phase,
            "merge_initiated": point.phase > 0,
            "exposure": point.exposure,
            "x_a_m": point.state.av.position,
            "v_a_mps": point.state.av.speed,
            "a_a_requested_mps2": point.av_requested_acceleration,
            "a_a_effective_mps2": point.av_effective_acceleration,
            "x_h_m": point.state.hv.position,
            "v_h_mps": point.state.hv.speed,
            "a_h_requested_mps2": point.hv_requested_acceleration,
            "a_h_effective_mps2": point.hv_effective_acceleration,
            "rear_gap_m": point.gap,
            "closing_speed_mps": point.relative_closing_speed,
            "required_gap_m": point.gap_requirement,
            "safety_margin_m": point.margin,
            "ttc_s": point.ttc,
            "terminal_reason": (
                trace.terminal_status if step_index == len(trace.trajectory) - 1 else None
            ),
        }


def _policy_pair_rows(
    trace: RunTrace, config: Mapping[str, Any]
) -> Iterable[dict[str, Any]]:
    decision_dt = float(config["timing"]["decision_interval_s"])
    margin_threshold = float(config["solver"]["merge_margin_feasible_threshold_m"])
    action_rank = {
        code: index + 1 for index, code in enumerate(config["av_actions"]["order"])
    }
    for decision in trace.decisions:
        belief = decision.belief.as_dict()
        for candidate in decision.solution.candidates:
            merge_candidate = (
                candidate.action in {AvAction.IMMEDIATE, AvAction.ACCELERATE}
                and candidate.trigger_time is not None
            )
            trigger_index = (
                None
                if candidate.trigger_time is None
                else round(candidate.trigger_time / decision_dt)
            )
            for evaluation in candidate.state_evaluations:
                rollout = evaluation.best_rollout
                state_utility = av_utility(
                    safety=rollout.safety_score,
                    efficiency=rollout.efficiency_score,
                    control_cost=rollout.av_control_effort_score,
                    profile=trace.key.av_profile,
                    config=config,
                )
                state_safe = (
                    rollout.minimum_margin is not None
                    and rollout.minimum_margin >= margin_threshold
                    and not rollout.conflict
                    if merge_candidate
                    else None
                )
                yield {
                    "run_id": trace.key.run_id,
                    "decision_epoch": decision.epoch,
                    "candidate_av_action": candidate.action.value,
                    "candidate_trigger_index": trigger_index,
                    "candidate_trigger_time_s": candidate.trigger_time,
                    "latent_state_id": evaluation.latent_state.state_id,
                    "hv_profile": evaluation.latent_state.hv_profile,
                    "delay_nominal_s": evaluation.latent_state.nominal_delay,
                    "hv_best_response": evaluation.best_response.value,
                    "used_conflict_fallback": evaluation.used_conflict_fallback,
                    "merge_initiated": rollout.merge_initiated,
                    "merge_completed": rollout.merge_completed,
                    "min_predicted_margin_m": rollout.minimum_margin,
                    "min_predicted_gap_m": rollout.minimum_gap,
                    "posterior_state_probability": belief[
                        evaluation.latent_state.state_id
                    ],
                    "state_safe": state_safe,
                    "posterior_safe_probability": candidate.posterior_safe_probability,
                    "feasible_merge": candidate.feasible_merge,
                    "av_safety_score": rollout.safety_score,
                    "av_efficiency_score": rollout.efficiency_score,
                    "av_control_effort_raw": rollout.av_control_effort_raw,
                    "av_control_effort_score": rollout.av_control_effort_score,
                    "av_utility_state": state_utility,
                    "av_expected_utility": candidate.expected_av_utility,
                    "hv_safety_score": rollout.safety_score,
                    "hv_speed_score": rollout.hv_speed_score,
                    "hv_position_score": rollout.hv_position_score,
                    "hv_control_effort_raw": rollout.hv_control_effort_raw,
                    "hv_control_effort_score": rollout.hv_control_effort_score,
                    "hv_utility": rollout.hv_utility,
                    "candidate_terminal_status": rollout.terminal_status,
                    "selected_candidate": candidate is decision.solution.selected,
                    "leader_tie_break_rank": action_rank[candidate.action.value],
                }

