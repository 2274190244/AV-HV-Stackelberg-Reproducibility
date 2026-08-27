#!/usr/bin/env python3
"""Fail-closed aggregate validation for the sensitivity extension.

The validator checks current files in place; it never trusts a stale comparison
report. It is intended to run after formal data and analysis regeneration.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.sensitivity import execution_plan, load_registry
from av_hv_sim.serialization import read_csv_auto

REQUIRED_TABLE_KEYS = {"scenarios", "game_instances", "decisions", "beliefs_bu"}
REQUIRED_GAME_COLUMNS = {
    "variant_id", "execution_seed", "run_id", "scenario_id", "av_profile",
    "true_latent_state_id", "information_condition", "merge_completed",
    "final_deferral", "final_av_action", "prediction_error_any",
}
REQUIRED_DECISION_COLUMNS = {
    "variant_id", "execution_seed", "run_id", "decision_epoch",
    "information_condition", "belief_id", "belief_updated", "update_opportunity",
    "prediction_error", "merge_initiated", "execution_status",
}
REQUIRED_BELIEF_COLUMNS = {
    "variant_id", "execution_seed", "run_id", "decision_epoch", "latent_state_id",
    "prior_probability", "posterior_probability", "true_state", "belief_id",
    "update_opportunity", "terminal_only",
}
REQUIRED_ANALYSIS_TABLES = {
    "outcome_summary_by_variant_condition.csv",
    "run_counts_by_variant_condition.csv",
    "primary_matched_contrasts_by_variant.csv",
    "policy_transitions_vs_baseline.csv",
    "belief_diagnostics_by_variant.csv",
    "mitigation_harm_by_variant.csv",
    "stochastic_seed_stability.csv",
    "waiting_interaction_results.csv",
    "numerical_and_bank_convergence.csv",
    "scenario_range_results.csv",
    "sensitivity_registry_status.csv",
    "validation_summary.csv",
}
REQUIRED_FIGURE_STEMS = {
    "figure_s1_completion_deferral",
    "figure_s2_three_matched_contrasts",
    "figure_s3_noise_median_iqr",
    "figure_s4_four_mismatch_tests",
    "figure_s5_waiting_2x2",
    "figure_s6_belief_learning",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_table(directory: Path, filename: str) -> Path:
    """Resolve a declared CSV across plain/gzip/xz representations."""

    declared = directory / filename
    candidates = [declared]
    if filename.endswith(".csv.gz"):
        candidates.extend([directory / f"{filename[:-3]}.xz", directory / filename[:-3]])
    elif filename.endswith(".csv.xz"):
        candidates.extend([directory / f"{filename[:-3]}.gz", directory / filename[:-3]])
    elif filename.endswith(".csv"):
        candidates.extend([directory / f"{filename}.gz", directory / f"{filename}.xz"])
    existing = [path for path in candidates if path.is_file()]
    if len(existing) != 1:
        raise ValueError(f"expected exactly one representation for {filename}; found {existing}")
    return existing[0]


def parse_frozen_hash_inventory(path: Path) -> list[tuple[str, int, str]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        if len(line) < 81 or line[64:66] != "  " or line[78:80] != "  ":
            raise ValueError(f"invalid fixed-width hash line {line_number}")
        expected, size_text, relative_path = line[:64], line[66:78], line[80:]
        if len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected):
            raise ValueError(f"invalid SHA-256 on line {line_number}")
        if not size_text.strip().isdigit() or not relative_path or Path(relative_path).is_absolute():
            raise ValueError(f"invalid size/path on line {line_number}")
        records.append((expected.lower(), int(size_text), relative_path))
    if not records:
        raise ValueError("empty frozen hash inventory")
    return records


def inspect_execution(variant: dict, seed: int) -> tuple[dict, list[str]]:
    directory = ROOT / "data/sensitivity" / variant["variant_id"] / f"seed_{seed:04d}"
    errors = []
    complete_path = directory / "complete.json"
    if not complete_path.is_file():
        return {"variant": variant["variant_id"], "seed": seed}, ["missing complete.json"]
    try:
        metadata = json.loads(complete_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"variant": variant["variant_id"], "seed": seed}, [f"invalid complete.json: {error}"]

    tables = metadata.get("tables")
    if not isinstance(tables, dict) or set(tables) != REQUIRED_TABLE_KEYS:
        errors.append(f"table metadata keys must equal {sorted(REQUIRED_TABLE_KEYS)}")
        tables = tables if isinstance(tables, dict) else {}

    paths = {}
    for key in REQUIRED_TABLE_KEYS:
        entry = tables.get(key, {})
        filename = entry.get("filename")
        if not filename:
            errors.append(f"{key}: missing filename metadata")
            continue
        try:
            path = resolve_table(directory, filename)
        except ValueError as error:
            errors.append(f"{key}: {error}")
            continue
        paths[key] = path
        expected_hash = entry.get("file_sha256")
        if path.name != filename:
            errors.append(f"{key}: representation differs from frozen metadata ({path.name} != {filename})")
        elif not expected_hash or sha256_file(path) != expected_hash:
            errors.append(f"{key}: current SHA-256 mismatch")

    if set(paths) != REQUIRED_TABLE_KEYS:
        return {"variant": variant["variant_id"], "seed": seed}, errors

    try:
        scenarios = read_csv_auto(paths["scenarios"], low_memory=False)
        games = read_csv_auto(paths["game_instances"], low_memory=False)
        decisions = read_csv_auto(paths["decisions"], low_memory=False)
        beliefs = read_csv_auto(paths["beliefs_bu"], low_memory=False)
    except Exception as error:
        errors.append(f"unreadable table: {error!r}")
        return {"variant": variant["variant_id"], "seed": seed}, errors

    expected_scenarios = int(variant["scenario_spec"]["count"])
    expected_runs = expected_scenarios * 3 * 9 * 4
    if len(scenarios) != expected_scenarios or scenarios.scenario_id.astype(str).duplicated().any():
        errors.append("scenario count/uniqueness mismatch")
    if len(games) != expected_runs:
        errors.append(f"game row count {len(games)} != {expected_runs}")
    for key, frame in (("scenarios", scenarios), ("game_instances", games), ("decisions", decisions), ("beliefs_bu", beliefs)):
        declared_rows = tables[key].get("row_count")
        if declared_rows != len(frame):
            errors.append(f"{key}: row_count metadata {declared_rows} != {len(frame)}")

    missing_games = REQUIRED_GAME_COLUMNS - set(games.columns)
    missing_decisions = REQUIRED_DECISION_COLUMNS - set(decisions.columns)
    missing_beliefs = REQUIRED_BELIEF_COLUMNS - set(beliefs.columns)
    if missing_games:
        errors.append(f"game columns missing: {sorted(missing_games)}")
    if missing_decisions:
        errors.append(f"decision columns missing: {sorted(missing_decisions)}")
    if missing_beliefs:
        errors.append(f"belief columns missing: {sorted(missing_beliefs)}")
    if missing_games or missing_decisions or missing_beliefs:
        return {"variant": variant["variant_id"], "seed": seed, "rows": len(games)}, errors

    identity = (variant["variant_id"], int(seed))
    for key, frame in (("scenarios", scenarios), ("games", games), ("decisions", decisions), ("beliefs", beliefs)):
        got = set(zip(frame.variant_id.astype(str), frame.execution_seed.astype(int)))
        if got != {identity}:
            errors.append(f"{key}: strict execution identity mismatch")

    matched_keys = ["scenario_id", "av_profile", "true_latent_state_id", "information_condition"]
    if games[matched_keys].duplicated().any() or games.run_id.duplicated().any():
        errors.append("duplicate game matched key or run_id")
    condition_counts = games.information_condition.value_counts().to_dict()
    expected_condition = expected_scenarios * 3 * 9
    if set(condition_counts) != {"CI", "OL", "FB", "BU"} or any(condition_counts[c] != expected_condition for c in condition_counts):
        errors.append("four-condition balance mismatch")
    if decisions[["run_id", "decision_epoch"]].duplicated().any():
        errors.append("duplicate decision run/epoch key")
    if {"predicted_hv_response", "realised_hv_response", "prediction_error"}.issubset(decisions.columns):
        eligible = decisions.predicted_hv_response.notna() & decisions.realised_hv_response.notna()
        expected_error = (
            decisions.loc[eligible, "predicted_hv_response"].astype(str).to_numpy()
            != decisions.loc[eligible, "realised_hv_response"].astype(str).to_numpy()
        )
        stored_error = decisions.loc[eligible, "prediction_error"].astype(bool).to_numpy()
        if not bool((expected_error == stored_error).all()):
            errors.append("prediction_error is not the response-value mismatch")
        per_run = decisions.loc[eligible].groupby("run_id").prediction_error.any()
        stored_per_run = games.set_index("run_id").prediction_error_any.reindex(per_run.index).astype(bool)
        if not bool((per_run.astype(bool).to_numpy() == stored_per_run.to_numpy()).all()):
            errors.append("prediction_error_any is inconsistent with decision rows")
    else:
        errors.append("decision response-value columns missing")
    if beliefs[["run_id", "decision_epoch", "latent_state_id"]].duplicated().any():
        errors.append("duplicate belief run/epoch/state key")

    game_runs = set(games.run_id.astype(str))
    bu_runs = set(games.loc[games.information_condition == "BU", "run_id"].astype(str))
    if not set(decisions.run_id.astype(str)).issubset(game_runs):
        errors.append("decision run foreign-key failure")
    if not set(beliefs.run_id.astype(str)).issubset(bu_runs):
        errors.append("belief run foreign-key failure")
    decision_beliefs = set(
        decisions.loc[decisions.information_condition == "BU", "belief_id"].dropna().astype(str)
    )
    belief_ids = set(beliefs.belief_id.dropna().astype(str))
    if not decision_beliefs.issubset(belief_ids):
        errors.append("BU decision belief_id foreign-key failure")

    posterior_sums = beliefs.groupby(["run_id", "decision_epoch"]).posterior_probability.sum()
    if not np.allclose(posterior_sums.to_numpy(dtype=float), 1.0, rtol=0.0, atol=1e-9):
        errors.append("posterior probabilities do not sum to one")
    if ((beliefs.posterior_probability < -1e-12) | (beliefs.posterior_probability > 1 + 1e-12)).any():
        errors.append("posterior probability outside [0,1]")
    true_counts = beliefs.groupby(["run_id", "decision_epoch"]).true_state.sum()
    if not (true_counts == 1).all():
        errors.append("belief snapshots do not contain exactly one true state")

    audit_columns = {
        "true_interval_mean_mps2", "predicted_interval_acceleration_mps2",
        "observed_interval_acceleration_mps2", "noise_draw_mps2",
        "observation_noise_sigma_mps2", "mismatch_type",
        "posterior_entropy_nats", "modal_state_indicator",
    }
    missing_audit = audit_columns - set(beliefs.columns)
    if missing_audit:
        errors.append(f"belief audit columns missing: {sorted(missing_audit)}")
    else:
        sigma = float(variant.get("observation_noise_std_mps2", 0.0))
        update_rows = beliefs[beliefs.decision_epoch.astype(int) > 0]
        scalar_columns = [
            "true_interval_mean_mps2", "predicted_interval_acceleration_mps2",
            "observed_interval_acceleration_mps2", "noise_draw_mps2",
            "observation_noise_sigma_mps2",
        ]
        if sigma > 0.0:
            if update_rows[scalar_columns].isna().any().any():
                errors.append("stochastic BU interval audit contains missing scalar values")
            else:
                residual = (
                    update_rows.observed_interval_acceleration_mps2.astype(float)
                    - update_rows.true_interval_mean_mps2.astype(float)
                    - update_rows.noise_draw_mps2.astype(float)
                )
                # Writer serialization uses .12g. Three independently rounded
                # operands have a worst-case residual near 1e-11; 2e-11 is a
                # strict serialization-aware bound, not a model tolerance.
                if not np.allclose(residual.to_numpy(), 0.0, rtol=0.0, atol=2e-11):
                    errors.append("stochastic BU noise draw identity failure")
                if not np.allclose(
                    update_rows.observation_noise_sigma_mps2.astype(float).to_numpy(),
                    sigma, rtol=0.0, atol=0.0,
                ):
                    errors.append("stochastic BU sigma audit mismatch")
                snapshot = update_rows.groupby(["run_id", "decision_epoch"])
                for column in (
                    "true_interval_mean_mps2", "observed_interval_acceleration_mps2",
                    "noise_draw_mps2", "observation_noise_sigma_mps2",
                ):
                    if (snapshot[column].nunique(dropna=False) != 1).any():
                        errors.append(f"stochastic BU {column} is not one scalar per interval")
        elif update_rows[scalar_columns].notna().any().any():
            errors.append("deterministic BU unexpectedly contains interval-scalar noise audit")

    commits = decisions.loc[decisions.merge_initiated.astype(bool)].groupby("run_id").decision_epoch.min()
    max_epochs = decisions.groupby("run_id").decision_epoch.max()
    if len(commits) and (max_epochs.reindex(commits.index) > commits).any():
        errors.append("post-commit executable decision detected")
    terminal_epochs = beliefs.loc[beliefs.terminal_only.astype(bool), ["run_id", "decision_epoch"]].drop_duplicates()
    if len(terminal_epochs):
        terminal_keys = set(map(tuple, terminal_epochs.itertuples(index=False, name=None)))
        decision_keys = set(map(tuple, decisions[["run_id", "decision_epoch"]].itertuples(index=False, name=None)))
        if terminal_keys & decision_keys:
            errors.append("terminal-only belief snapshot has an executable decision")

    if metadata.get("status") != "PASS" or metadata.get("variant_id") != identity[0] or int(metadata.get("execution_seed", -1)) != identity[1]:
        errors.append("completion metadata status/identity mismatch")
    if metadata.get("run_count") != len(games) or metadata.get("decision_count") != len(decisions):
        errors.append("completion metadata row count mismatch")
    if set(metadata.get("simulated_conditions", [])) != set(variant["simulate_conditions"]):
        errors.append("strict simulated-condition metadata mismatch")
    expected_reused = {"CI", "OL", "FB", "BU"} - set(variant["simulate_conditions"])
    if set(metadata.get("reused_conditions", [])) != expected_reused:
        errors.append("strict reused-condition metadata mismatch")

    summary = {
        "variant": variant["variant_id"], "seed": seed, "rows": len(games),
        "expected": expected_runs, "decision_rows": len(decisions), "belief_rows": len(beliefs),
    }
    return summary, errors


def main() -> int:
    registry = load_registry(ROOT / "config/sensitivity/sensitivity_registry.json")
    checks, per_execution = [], []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    plan = list(execution_plan(registry))
    total_archived = 0
    total_expected = sum(int(variant["scenario_spec"]["count"]) * 108 for variant, _ in plan)
    for variant, seed in plan:
        summary, errors = inspect_execution(variant, seed)
        total_archived += int(summary.get("rows", 0))
        per_execution.append({**summary, "status": "PASS" if not errors else "FAIL", "errors": "; ".join(errors)})
        check(f"execution {variant['variant_id']} seed {seed}", not errors, "; ".join(errors))
    check("all registered executions present and valid", len(per_execution) == len(plan) and all(row["status"] == "PASS" for row in per_execution), f"{sum(row['status'] == 'PASS' for row in per_execution)}/{len(plan)}")
    check("dynamic aggregate row count", total_archived == total_expected, f"{total_archived:,}/{total_expected:,}")

    baseline_path = ROOT / "data/baseline/scenarios.csv"
    try:
        baseline = read_csv_auto(baseline_path, low_memory=False)
        baseline_ids = set(baseline.scenario_id.astype(str))
        check("baseline scenarios unique", not baseline.scenario_id.astype(str).duplicated().any(), f"n={len(baseline)}")
        coordinate_columns = ["lhs_u_v_a", "lhs_u_closing_speed", "lhs_u_safety_margin"]
        strict_columns = [
            "master_seed", "lhs_row_index", *coordinate_columns,
            "v_a_initial_mps", "closing_speed_initial_mps", "safety_margin_initial_m",
            "v_h_initial_mps", "required_gap_initial_m", "rear_gap_initial_m",
            "x_h_initial_m", "x_a_initial_m", "vehicle_length_m",
        ]

        def _exact_copy_ok(frame: pd.DataFrame) -> tuple[bool, str]:
            """Strict field-for-field equality against authoritative baseline rows."""
            merged = frame.merge(
                baseline[["scenario_id", *strict_columns]],
                on="scenario_id", suffixes=("", "_baseline"), validate="one_to_one",
            )
            if len(merged) != len(frame):
                return False, f"matched {len(merged)}/{len(frame)} baseline rows"
            for column in strict_columns:
                left = merged[column].to_numpy()
                right = merged[f"{column}_baseline"].to_numpy()
                equal = (left == right) | (pd.isna(left) & pd.isna(right))
                if not bool(equal.all()):
                    return False, f"{column}: {int((~equal).sum())} rows differ"
            return True, f"{len(merged)} rows exact-copy"

        for variant_id in ("scenario_narrow", "scenario_challenging"):
            scenarios = read_csv_auto(ROOT / "data/sensitivity" / variant_id / "seed_0000/scenarios.csv", low_memory=False)
            joined = scenarios.merge(baseline[["scenario_id", *coordinate_columns]], on="scenario_id", suffixes=("", "_baseline"), validate="one_to_one")
            left = joined[coordinate_columns].to_numpy(dtype=float)
            right = joined[[f"{column}_baseline" for column in coordinate_columns]].to_numpy(dtype=float)
            coordinates_exact = bool((left == right).all())
            check(f"{variant_id}: strict matched remap", len(joined) == len(baseline) and set(scenarios.scenario_id.astype(str)) == baseline_ids and coordinates_exact, f"n={len(scenarios)}")
        bank250 = read_csv_auto(ROOT / "data/sensitivity/bank_250_coverage/seed_0000/scenarios.csv", low_memory=False)
        bank1000 = read_csv_auto(ROOT / "data/sensitivity/bank_1000_augmented/seed_0000/scenarios.csv", low_memory=False)
        ok250, detail250 = _exact_copy_ok(bank250)
        check("bank_250 strict subset/count", len(bank250) == 250 and set(bank250.scenario_id.astype(str)).issubset(baseline_ids))
        check("bank_250 selected rows exact-copy baseline", ok250, detail250)
        original1000 = bank1000[bank1000.scenario_id.astype(str).isin(baseline_ids)]
        ok1000, detail1000 = _exact_copy_ok(original1000)
        check("bank_1000 strict superset/count", len(bank1000) == 1000 and baseline_ids.issubset(set(bank1000.scenario_id.astype(str))))
        check("bank_1000 original500 exact-copy baseline", len(original1000) == 500 and ok1000, detail1000)
    except Exception as error:
        check("strict scenario checks", False, repr(error))

    noise_ids = {"observation_noise_025", "observation_noise_050", "observation_noise_100", "joint_noise050_mismatch_adverse"}
    variants = {variant["variant_id"]: variant for variant in registry["variants"]}
    for variant_id in sorted(noise_ids):
        seeds = variants.get(variant_id, {}).get("execution_seeds")
        check(f"{variant_id}: ten fixed noise seeds", seeds == list(range(1101, 1111)), str(seeds))

    inventory_path = ROOT / "metadata/baseline_frozen_hashes_before.txt"
    try:
        inventory = parse_frozen_hash_inventory(inventory_path)
        failures = []
        for expected_hash, expected_size, relative_path in inventory:
            target = ROOT / relative_path
            if not target.is_file() or target.stat().st_size != expected_size or sha256_file(target) != expected_hash:
                failures.append(relative_path)
        check("on-site frozen baseline hash audit", not failures, f"{len(inventory) - len(failures)}/{len(inventory)} identical; failures={failures[:5]}")
    except Exception as error:
        check("on-site frozen baseline hash audit", False, repr(error))

    table_dir = ROOT / "analysis/sensitivity/tables"
    missing_tables = sorted(name for name in REQUIRED_ANALYSIS_TABLES if not (table_dir / name).is_file())
    check("required sensitivity tables gate", not missing_tables, str(missing_tables))
    figure_dir = ROOT / "analysis/sensitivity/figures"
    missing_figures = sorted(f"{stem}.{suffix}" for stem in REQUIRED_FIGURE_STEMS for suffix in ("png", "pdf") if not (figure_dir / f"{stem}.{suffix}").is_file())
    check("required S1-S6 figures gate", not missing_figures, str(missing_figures))

    overall_ok = all(item["status"] == "PASS" for item in checks)
    rows = [
        "# Aggregate Sensitivity Validation Report", "",
        f"Overview: {sum(row['status'] == 'PASS' for row in per_execution)}/{len(plan)} executions valid; "
        f"{total_archived:,} archived run-level records (expected {total_expected:,}).", "", "## Checks", "",
    ]
    rows.extend(f"- [{item['status']}] {item['check']}" + (f" — {item['detail']}" if item["detail"] else "") for item in checks)
    rows.extend(["", "## Per-execution summary", "", "| variant | seed | archived | expected | decisions | beliefs | status | errors |", "|---|---:|---:|---:|---:|---:|---|---|"])
    rows.extend(
        f"| {item.get('variant', '')} | {item.get('seed', '')} | {item.get('rows', 0)} | {item.get('expected', '')} | "
        f"{item.get('decision_rows', '')} | {item.get('belief_rows', '')} | {item['status']} | {item['errors']} |"
        for item in per_execution
    )
    rows.extend(["", f"**OVERALL:** {'PASS' if overall_ok else 'FAIL'}"])
    output = ROOT / "logs/sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    (output / "aggregate_validation_report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pd.DataFrame(checks).to_csv(output / "aggregate_validation_checks.csv", index=False)
    print("OVERALL", "PASS" if overall_ok else "FAIL", "->", output / "aggregate_validation_report.md")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
