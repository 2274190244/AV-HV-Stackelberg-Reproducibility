"""Strict loading and semantic validation for the simulation configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import jsonschema


class ConfigError(ValueError):
    """Raised when a configuration is incomplete, unknown, or inconsistent."""


def _reject_json_constant(token: str) -> None:
    raise ConfigError(f"Non-finite JSON constant {token!r} is not permitted")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ConfigError(f"Duplicate JSON key {key!r} is not permitted")
        value[key] = item
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_object,
        )
    except ConfigError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read valid UTF-8 JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration root in {path} must be a JSON object")
    return value


def load_config(path: Path) -> dict[str, Any]:
    """Load a configuration and reject every undeclared or inconsistent value."""

    path = Path(path)
    schema_path = path.with_name("config.schema.json")
    if not schema_path.is_file():
        raise ConfigError(f"Configuration schema is missing: {schema_path}")
    value = _read_json(path)
    validate_config(value, schema_path)
    return value


def validate_config(value: Mapping[str, Any], schema_path: Path) -> None:
    """Validate JSON structure and all cross-field invariants."""

    schema = _read_json(Path(schema_path))
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(value), key=lambda error: list(error.absolute_path))
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        raise ConfigError(f"{location}: {error.message}")

    _validate_weight_sums(value)
    _validate_prior(value)
    _validate_orders_and_counts(value)
    _validate_lhs(value)
    _validate_time_grid(value)
    _validate_numeric_relationships(value)
    _validate_output_contract(value)


def _validate_weight_sums(value: Mapping[str, Any]) -> None:
    for kind, key in (("AV", "av_profiles"), ("HV", "hv_profiles")):
        for name, profile in value[key].items():
            total = math.fsum(float(weight) for weight in profile["weights"].values())
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
                raise ConfigError(
                    f"Weights for {kind} profile {name} sum to {total:.17g}, not 1.0"
                )


def _validate_prior(value: Mapping[str, Any]) -> None:
    belief = value["belief"]
    probabilities = [float(probability) for probability in belief["prior_probabilities"]]
    if any(probability <= 0.0 for probability in probabilities):
        raise ConfigError("Every latent state must have strictly positive prior support")
    total = math.fsum(probabilities)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ConfigError(f"Prior probabilities sum to {total:.17g}, not 1.0")


def _validate_orders_and_counts(value: Mapping[str, Any]) -> None:
    experiment = value["experiment"]
    av_order = experiment["av_profile_order"]
    hv_order = experiment["hv_profile_order"]
    condition_order = experiment["information_condition_order"]
    delay_order = [float(delay) for delay in experiment["delay_order_s"]]

    if len(av_order) != len(set(av_order)) or set(av_order) != set(value["av_profiles"]):
        raise ConfigError("AV profile order must contain every declared AV profile exactly once")
    if len(hv_order) != len(set(hv_order)) or set(hv_order) != set(value["hv_profiles"]):
        raise ConfigError("HV profile order must contain every declared HV profile exactly once")
    if condition_order != value["information_conditions"]:
        raise ConfigError("Information-condition orders are inconsistent")
    if set(condition_order) != set(value["condition_rules"]):
        raise ConfigError("Condition rules must cover every information condition exactly once")
    if value["av_actions"]["order"] != ["A1", "A2", "A3"]:
        raise ConfigError("AV action order must be A1, A2, A3")
    if value["hv_actions"]["order"] != ["H1", "H2", "H3"]:
        raise ConfigError("HV action order must be H1, H2, H3")

    latent_states = value["latent_states"]
    state_ids = [state["state_id"] for state in latent_states]
    if len(set(state_ids)) != len(state_ids):
        raise ConfigError("Latent-state identifiers must be unique")
    if state_ids != value["belief"]["state_order"]:
        raise ConfigError("Belief state order must exactly match latent_states order")
    if value["belief"]["prior_anchor_state_id"] not in state_ids:
        raise ConfigError("Prior anchor must identify a declared latent state")
    for state in latent_states:
        if state["hv_profile"] not in hv_order:
            raise ConfigError(f"Unknown HV profile in latent state {state['state_id']}")
        if float(state["nominal_delay_s"]) not in delay_order:
            raise ConfigError(f"Unknown delay in latent state {state['state_id']}")

    expected_state_pairs = [
        (profile, delay) for profile in hv_order for delay in delay_order
    ]
    actual_state_pairs = [
        (state["hv_profile"], float(state["nominal_delay_s"])) for state in latent_states
    ]
    if actual_state_pairs != expected_state_pairs:
        raise ConfigError("Latent states must follow the configured profile-delay Cartesian order")

    factors = len(av_order) * len(latent_states) * len(condition_order)
    expected_runs = int(experiment["scenario_count"]) * factors
    expected_pilot_runs = int(experiment["pilot_scenario_count"]) * factors
    if expected_runs != int(experiment["expected_run_count"]):
        raise ConfigError(
            f"Expected run count is {experiment['expected_run_count']}, but factors imply {expected_runs}"
        )
    if expected_pilot_runs != int(experiment["expected_pilot_run_count"]):
        raise ConfigError(
            "Expected pilot run count does not match the configured factor product"
        )


def _validate_lhs(value: Mapping[str, Any]) -> None:
    lhs = value["lhs"]
    dimensions = lhs["dimension_order"]
    if len(dimensions) != int(lhs["d"]):
        raise ConfigError("LHS dimension order length must equal d")
    if len(dimensions) != len(set(dimensions)) or set(dimensions) != set(lhs["bounds"]):
        raise ConfigError("LHS dimension order must contain every bound exactly once")
    for name, bounds in lhs["bounds"].items():
        if not float(bounds[0]) < float(bounds[1]):
            raise ConfigError(f"LHS lower bound must be below upper bound for {name}")


def _integer_multiple(numerator: float, denominator: float, label: str) -> int:
    ratio = numerator / denominator
    rounded = round(ratio)
    if not math.isclose(ratio, rounded, rel_tol=0.0, abs_tol=1e-10):
        raise ConfigError(f"{label} must be an integer multiple of its base interval")
    return int(rounded)


def _validate_time_grid(value: Mapping[str, Any]) -> None:
    timing = value["timing"]
    dt = float(timing["integration_step_s"])
    decision_dt = float(timing["decision_interval_s"])
    wait = float(timing["waiting_horizon_s"])
    transition = float(timing["lateral_transition_s"])
    response = float(timing["response_pulse_s"])
    buffer = float(timing["post_merge_buffer_s"])
    maximum = float(timing["maximum_horizon_s"])

    _integer_multiple(decision_dt, dt, "Decision interval")
    decision_count = _integer_multiple(wait, decision_dt, "Wait horizon")
    _integer_multiple(transition, dt, "Lateral transition")
    _integer_multiple(response, dt, "Response pulse")
    _integer_multiple(buffer, dt, "Post-merge buffer")
    _integer_multiple(maximum, dt, "Maximum horizon")

    if timing["executable_decision_epochs"] != list(range(decision_count)):
        raise ConfigError("Executable decision epochs must be consecutive from zero")
    if int(timing["terminal_belief_epoch"]) != decision_count:
        raise ConfigError("Terminal belief epoch must equal the number of executable intervals")
    if value["belief"]["update_before_executable_epochs"] != list(range(1, decision_count)):
        raise ConfigError("Belief-update epochs must be executable epochs 1 through Nd-1")
    if int(value["belief"]["terminal_update_epoch"]) != decision_count:
        raise ConfigError("Belief terminal update epoch must equal Nd")


def _validate_numeric_relationships(value: Mapping[str, Any]) -> None:
    timing = value["timing"]
    model = value["model"]
    utility = value["utility"]
    solver = value["solver"]

    expected_maximum = math.fsum(
        [
            float(timing["waiting_horizon_s"]),
            float(timing["lateral_transition_s"]),
            float(timing["post_merge_buffer_s"]),
        ]
    )
    if not math.isclose(
        float(timing["maximum_horizon_s"]), expected_maximum, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ConfigError("Maximum horizon must equal wait plus transition plus buffer")
    expected_lookahead = float(timing["lateral_transition_s"]) + float(
        timing["post_merge_buffer_s"]
    )
    if not math.isclose(
        float(solver["a2_lookahead_s"]), expected_lookahead, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ConfigError("A2 look-ahead must equal transition plus post-merge buffer")
    if not float(model["minimum_speed_mps"]) < float(model["maximum_speed_mps"]):
        raise ConfigError("Minimum speed must be below maximum speed")
    if float(model["hv_yield_acceleration_mps2"]) >= 0.0:
        raise ConfigError("HV yield acceleration must be negative")
    if float(model["hv_block_acceleration_mps2"]) <= 0.0:
        raise ConfigError("HV block acceleration must be positive")

    for name in (
        "safety_margin_bounds_m",
        "av_control_effort_bounds_m2_s3",
        "hv_control_effort_bounds_m2_s3",
        "hv_final_speed_change_bounds_mps",
        "hv_position_change_bounds_m",
    ):
        lower, upper = map(float, utility[name])
        if not lower < upper:
            raise ConfigError(f"Utility bounds must be increasing for {name}")


def _validate_output_contract(value: Mapping[str, Any]) -> None:
    tables = value["output_tables"]
    filenames: set[str] = set()
    for table_name, table in tables.items():
        columns = table["columns"]
        if len(columns) != len(set(columns)):
            raise ConfigError(f"Duplicate output column in table {table_name}")
        for key in [*table["primary_key"], *table["row_sort"]]:
            if key not in columns:
                raise ConfigError(f"Output key {key} is not a column of table {table_name}")
        filename = table["filename"]
        if filename in filenames:
            raise ConfigError(f"Duplicate output filename {filename}")
        filenames.add(filename)
        if table["compression"] == "gzip" and not filename.endswith(".gz"):
            raise ConfigError(f"Gzip table {table_name} must use a .gz filename")
        if table["compression"] == "none" and filename.endswith(".gz"):
            raise ConfigError(f"Uncompressed table {table_name} cannot use a .gz filename")
