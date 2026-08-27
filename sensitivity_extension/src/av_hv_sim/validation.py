"""Appendix C registry and database-level validation reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from .policies import AvAction


APPENDIX_C_TEST_AREAS = (
    "Kinematics",
    "Acceleration bounds",
    "Closing-speed logic",
    "Safety boundary",
    "Infeasible merge",
    "A2 no trigger",
    "Response-onset timing",
    "Tie handling",
    "Conflict fallback",
    "Open-loop execution branch",
    "Complete-information merge invariant",
    "Outcome denominators",
    "Belief normalisation",
    "Complete-information belief invariant",
    "Frozen-belief baseline",
    "Prior support",
    "Posterior safety screen",
    "Commitment boundary",
    "Belief-isolation contrast",
    "Initial-epoch ordering",
    "Observation intervals",
    "Prior independence",
    "Candidate-plan parity",
    "Learning opportunity",
    "Posterior-safe A2 trigger",
    "Open-loop waiting schedule",
    "Terminal posterior ordering",
    "Index separation",
    "No-exposure outcomes",
    "Action support and dominance",
)


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    name: str
    passed: bool
    details: str

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"


@dataclass(frozen=True, slots=True)
class ValidationReport:
    checks: tuple[ValidationCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": "PASS" if self.passed else "FAIL",
            "check_count": len(self.checks),
            "checks": [
                {**asdict(check), "status": check.status} for check in self.checks
            ],
        }


def classify_paired_adverse(fb_value: bool, bu_value: bool) -> tuple[bool, bool]:
    """Return symmetric mitigation and harm indicators for one paired event."""

    return bool(fb_value and not bu_value), bool(not fb_value and bu_value)


def action_support_check(actions: Iterable[AvAction | str]) -> ValidationCheck:
    codes = [action.value if isinstance(action, AvAction) else str(action) for action in actions]
    counts = {code: codes.count(code) for code in ("A1", "A2", "A3")}
    missing = [code for code, count in counts.items() if count == 0]
    details = f"selection_counts={counts}"
    if missing:
        details += f"; missing_actions={missing}"
    return ValidationCheck(
        name="Action support and dominance",
        passed=not missing,
        details=details,
    )


def validate_database_directory(
    data_directory: Path,
    config: Mapping[str, Any],
    *,
    expected_scenarios: int | None = None,
    expected_runs: int | None = None,
) -> ValidationReport:
    """Validate final table relationships and central methodology invariants."""

    data_directory = Path(data_directory)
    specs = config["output_tables"]
    checks: list[ValidationCheck] = []

    required_tables = (
        "scenarios",
        "game_instances",
        "decisions",
        "beliefs",
        "trajectories",
        "policy_pairs",
    )
    missing_files = [
        specs[name]["filename"]
        for name in required_tables
        if not (data_directory / specs[name]["filename"]).is_file()
    ]
    checks.append(
        ValidationCheck(
            "Required files",
            not missing_files,
            "all six data tables present" if not missing_files else f"missing={missing_files}",
        )
    )
    if missing_files:
        return ValidationReport(tuple(checks))

    scenarios = pd.read_csv(data_directory / specs["scenarios"]["filename"])
    games = pd.read_csv(data_directory / specs["game_instances"]["filename"])
    decisions = pd.read_csv(data_directory / specs["decisions"]["filename"])
    beliefs = pd.read_csv(data_directory / specs["beliefs"]["filename"])

    expected_scenarios = (
        int(config["experiment"]["scenario_count"])
        if expected_scenarios is None
        else expected_scenarios
    )
    expected_runs = (
        int(config["experiment"]["expected_run_count"])
        if expected_runs is None
        else expected_runs
    )
    checks.extend(
        [
            ValidationCheck(
                "Scenario row count",
                len(scenarios) == expected_scenarios,
                f"observed={len(scenarios)}; expected={expected_scenarios}",
            ),
            ValidationCheck(
                "Game-instance row count",
                len(games) == expected_runs,
                f"observed={len(games)}; expected={expected_runs}",
            ),
            ValidationCheck(
                "Scenario primary key",
                scenarios["scenario_id"].is_unique,
                f"duplicates={int(scenarios['scenario_id'].duplicated().sum())}",
            ),
            ValidationCheck(
                "Run primary key",
                games["run_id"].is_unique,
                f"duplicates={int(games['run_id'].duplicated().sum())}",
            ),
        ]
    )

    scenario_ids = set(scenarios["scenario_id"])
    run_ids = set(games["run_id"])
    checks.append(
        ValidationCheck(
            "Scenario foreign key",
            set(games["scenario_id"]) <= scenario_ids,
            f"orphan_count={len(set(games['scenario_id']) - scenario_ids)}",
        )
    )
    for table_name, frame in (("decisions", decisions), ("beliefs", beliefs)):
        orphan_count = len(set(frame["run_id"]) - run_ids)
        checks.append(
            ValidationCheck(
                f"{table_name} run foreign key",
                orphan_count == 0,
                f"orphan_count={orphan_count}",
            )
        )

    matched_columns = [
        "scenario_id",
        "av_profile",
        "true_latent_state_id",
    ]
    condition_counts = games.groupby(matched_columns, observed=True)[
        "information_condition"
    ].nunique()
    checks.append(
        ValidationCheck(
            "Four matched conditions",
            bool((condition_counts == 4).all()),
            f"invalid_cells={int((condition_counts != 4).sum())}",
        )
    )

    decision_key_duplicates = int(
        decisions.duplicated(["run_id", "decision_epoch"]).sum()
    )
    belief_key_duplicates = int(
        beliefs.duplicated(["run_id", "decision_epoch", "latent_state_id"]).sum()
    )
    checks.extend(
        [
            ValidationCheck(
                "Decision primary key", decision_key_duplicates == 0,
                f"duplicates={decision_key_duplicates}",
            ),
            ValidationCheck(
                "Belief primary key", belief_key_duplicates == 0,
                f"duplicates={belief_key_duplicates}",
            ),
        ]
    )

    posterior_sums = beliefs.groupby(
        ["run_id", "decision_epoch"], observed=True
    )["posterior_probability"].sum()
    posterior_error = (posterior_sums - 1.0).abs()
    checks.append(
        ValidationCheck(
            "Posterior normalisation",
            bool((posterior_error <= 1e-10).all()),
            f"maximum_absolute_error={posterior_error.max():.3g}",
        )
    )
    checks.append(
        ValidationCheck(
            "No seventh action",
            bool((decisions["decision_epoch"] <= 5).all()),
            f"maximum_epoch={int(decisions['decision_epoch'].max())}",
        )
    )

    no_exposure = games["exposure_present"] == 0
    no_exposure_ok = bool(
        games.loc[no_exposure, ["min_margin_m", "min_gap_m", "min_ttc_s"]]
        .isna()
        .all()
        .all()
    ) and bool(
        (
            games.loc[
                no_exposure,
                ["closing_exposure", "margin_violation", "critical_ttc", "conflict"],
            ]
            == 0
        )
        .all()
        .all()
    )
    checks.append(
        ValidationCheck(
            "No-exposure missingness", no_exposure_ok,
            f"no_exposure_runs={int(no_exposure.sum())}",
        )
    )

    for table_name in ("trajectories", "policy_pairs"):
        path = data_directory / specs[table_name]["filename"]
        orphan_count = 0
        row_count = 0
        for chunk in pd.read_csv(path, usecols=["run_id"], chunksize=250_000):
            row_count += len(chunk)
            orphan_count += sum(run_id not in run_ids for run_id in chunk["run_id"].unique())
        checks.append(
            ValidationCheck(
                f"{table_name} run foreign key",
                orphan_count == 0,
                f"rows={row_count}; orphan_id_chunks={orphan_count}",
            )
        )

    action_check = action_support_check(games["final_av_action"])
    checks.append(action_check)
    return ValidationReport(tuple(checks))

