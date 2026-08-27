"""Descriptive, matched, sequential, and belief analyses for the frozen baseline database."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


MATCH_KEYS = ("scenario_id", "av_profile", "true_latent_state_id")
PRIMARY_CONTRASTS = (
    ("BU_minus_FB", "BU", "FB", "Total within-model consequence of enabling unilateral belief updating"),
    ("FB_minus_OL", "FB", "OL", "Total within-model consequence of state feedback and repeated re-solving"),
    ("CI_minus_BU", "CI", "BU", "Residual complete-information gap"),
)

BINARY_METRICS = {
    "merge_completed": "higher",
    "final_deferral": "lower",
    "margin_violation": "lower",
    "critical_ttc": "lower",
    "conflict": "lower",
    "prediction_error_any": "lower",
}

CONTINUOUS_METRICS = {
    "waiting_time_s": "lower",
    "min_margin_m": "higher",
    "min_ttc_s": "higher",
    "av_control_effort_m2_s3": "lower",
    "hv_control_effort_m2_s3": "lower",
    "terminal_true_state_probability": "higher",
    "terminal_entropy_nats": "lower",
}

EFFICIENCY_CONTROL_METRICS = (
    "initiation_time_s",
    "completion_time_s",
    "waiting_time_s",
    "temporary_wait_count",
    "delta_v_a_mps",
    "av_control_effort_m2_s3",
    "hv_control_effort_m2_s3",
)


def condition_summary(games: pd.DataFrame) -> pd.DataFrame:
    """Summarise each information condition with explicit event denominators."""

    _require_columns(
        games,
        {
            "information_condition",
            *BINARY_METRICS,
            *CONTINUOUS_METRICS,
            "prediction_opportunity",
        },
    )
    rows: list[dict[str, object]] = []
    for condition, group in games.groupby("information_condition", sort=True):
        row: dict[str, object] = {
            "information_condition": condition,
            "run_count": int(len(group)),
        }
        for metric in BINARY_METRICS:
            if metric == "prediction_error_any":
                eligible = group[group["prediction_opportunity"] == 1]
                denominator = len(eligible)
                row[f"{metric}_denominator"] = int(denominator)
                row[f"{metric}_rate"] = (
                    float(eligible[metric].mean()) if denominator else np.nan
                )
            else:
                row[f"{metric}_denominator"] = int(group[metric].notna().sum())
                row[f"{metric}_rate"] = float(group[metric].mean())
        for metric in CONTINUOUS_METRICS:
            observed = group[metric].dropna()
            row[f"{metric}_denominator"] = int(len(observed))
            row[f"{metric}_mean"] = float(observed.mean()) if len(observed) else np.nan
            row[f"{metric}_median"] = (
                float(observed.median()) if len(observed) else np.nan
            )
            row[f"{metric}_q05"] = (
                float(observed.quantile(0.05)) if len(observed) else np.nan
            )
            row[f"{metric}_q25"] = (
                float(observed.quantile(0.25)) if len(observed) else np.nan
            )
            row[f"{metric}_q75"] = (
                float(observed.quantile(0.75)) if len(observed) else np.nan
            )
            row[f"{metric}_q95"] = (
                float(observed.quantile(0.95)) if len(observed) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def action_distribution(games: pd.DataFrame) -> pd.DataFrame:
    """Return final-action counts and proportions by condition and AV profile."""

    _require_columns(
        games, {"information_condition", "av_profile", "final_av_action"}
    )
    grouped = (
        games.groupby(
            ["information_condition", "av_profile", "final_av_action"],
            sort=True,
            observed=True,
        )
        .size()
        .rename("count")
        .reset_index()
    )
    grouped["denominator"] = grouped.groupby(
        ["information_condition", "av_profile"], observed=True
    )["count"].transform("sum")
    grouped["proportion"] = grouped["count"] / grouped["denominator"]
    return grouped


def hv_response_distribution(
    games: pd.DataFrame,
    *,
    response_order: Sequence[str] = ("H1", "H2", "H3"),
) -> pd.DataFrame:
    """Return realised HV-response support across the full factorial design.

    Zero-support response categories are retained, which makes the absence of H1/H2/H3
    explicit rather than silently dropping the category from tables and plots.
    """

    columns = [
        "information_condition",
        "av_profile",
        "true_hv_profile",
        "true_delay_nominal_s",
    ]
    _require_columns(games, {*columns, "realised_hv_response"})
    base = (
        games.groupby([*columns, "realised_hv_response"], sort=True, observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    strata = games[columns].drop_duplicates().sort_values(columns)
    response_frame = pd.DataFrame({"realised_hv_response": list(response_order)})
    complete = strata.merge(response_frame, how="cross")
    complete = complete.merge(base, on=[*columns, "realised_hv_response"], how="left")
    complete["count"] = complete["count"].fillna(0).astype(int)
    complete["denominator"] = complete.groupby(columns, observed=True)["count"].transform("sum")
    complete["proportion"] = np.where(
        complete["denominator"] > 0,
        complete["count"] / complete["denominator"],
        np.nan,
    )
    return complete.sort_values([*columns, "realised_hv_response"]).reset_index(drop=True)


def matched_contrasts(games: pd.DataFrame) -> pd.DataFrame:
    """Compute three preregistered within-cell contrasts without p-values."""

    required = {
        *MATCH_KEYS,
        "information_condition",
        *BINARY_METRICS,
        *CONTINUOUS_METRICS,
    }
    _require_columns(games, required)
    duplicate_count = int(
        games.duplicated([*MATCH_KEYS, "information_condition"]).sum()
    )
    if duplicate_count:
        raise ValueError(f"Duplicate matched design cell count: {duplicate_count}")

    pivot_cache: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, object]] = []
    for contrast_id, treatment, reference, interpretation in PRIMARY_CONTRASTS:
        for metric, direction in {**BINARY_METRICS, **CONTINUOUS_METRICS}.items():
            if metric not in pivot_cache:
                pivot_cache[metric] = games.pivot(
                    index=list(MATCH_KEYS),
                    columns="information_condition",
                    values=metric,
                )
            pivot = pivot_cache[metric]
            if treatment not in pivot or reference not in pivot:
                raise ValueError(
                    f"Contrast {contrast_id} requires {treatment} and {reference}"
                )
            pairs = pivot[[treatment, reference]].dropna()
            treatment_values = pairs[treatment].astype(float)
            reference_values = pairs[reference].astype(float)
            difference = treatment_values - reference_values
            ties = np.isclose(difference.to_numpy(), 0.0, rtol=0.0, atol=1e-12)
            if direction == "higher":
                improvements = difference.to_numpy() > 1e-12
                deteriorations = difference.to_numpy() < -1e-12
            else:
                improvements = difference.to_numpy() < -1e-12
                deteriorations = difference.to_numpy() > 1e-12
            rows.append(
                {
                    "contrast_id": contrast_id,
                    "treatment_condition": treatment,
                    "reference_condition": reference,
                    "interpretation": interpretation,
                    "metric": metric,
                    "metric_type": (
                        "binary" if metric in BINARY_METRICS else "continuous"
                    ),
                    "preferred_direction": direction,
                    "pair_count": int(len(pairs)),
                    "treatment_mean": (
                        float(treatment_values.mean()) if len(pairs) else np.nan
                    ),
                    "reference_mean": (
                        float(reference_values.mean()) if len(pairs) else np.nan
                    ),
                    "mean_difference": (
                        float(difference.mean()) if len(pairs) else np.nan
                    ),
                    "median_difference": (
                        float(difference.median()) if len(pairs) else np.nan
                    ),
                    "difference_q05": (
                        float(difference.quantile(0.05)) if len(pairs) else np.nan
                    ),
                    "difference_q95": (
                        float(difference.quantile(0.95)) if len(pairs) else np.nan
                    ),
                    "improvement_count": int(improvements.sum()),
                    "deterioration_count": int(deteriorations.sum()),
                    "tie_count": int(ties.sum()),
                    "denominator_rule": "complete matched pairs with metric observed in both conditions",
                }
            )
    return pd.DataFrame(rows)


def final_action_transitions(games: pd.DataFrame) -> pd.DataFrame:
    """Tabulate OL→FB, FB→BU and BU→CI final-action transitions.

    The output includes overall, single-factor, and full-factorial strata. This makes
    sparse policy changes visible without requiring post-hoc filtering of the raw runs.
    """

    required = {
        *MATCH_KEYS,
        "information_condition",
        "final_av_action",
        "true_hv_profile",
        "true_delay_nominal_s",
    }
    _require_columns(games, required)
    duplicate_count = int(games.duplicated([*MATCH_KEYS, "information_condition"]).sum())
    if duplicate_count:
        raise ValueError(f"Duplicate matched design cell count: {duplicate_count}")

    factor_map = (
        games[[*MATCH_KEYS, "true_hv_profile", "true_delay_nominal_s"]]
        .drop_duplicates(list(MATCH_KEYS))
        .set_index(list(MATCH_KEYS))
    )
    wide = games.pivot(
        index=list(MATCH_KEYS),
        columns="information_condition",
        values="final_av_action",
    ).join(factor_map)
    rows: list[dict[str, object]] = []
    specifications = (
        ("overall", []),
        ("av_profile", ["av_profile"]),
        ("true_hv_profile", ["true_hv_profile"]),
        ("true_delay", ["true_delay_nominal_s"]),
        ("full_factorial", ["av_profile", "true_hv_profile", "true_delay_nominal_s"]),
    )
    for contrast_id, treatment, reference, interpretation in PRIMARY_CONTRASTS:
        if treatment not in wide or reference not in wide:
            raise ValueError(f"Transition {contrast_id} requires {reference} and {treatment}")
        pair = wide[[reference, treatment, "true_hv_profile", "true_delay_nominal_s"]].dropna().reset_index()
        pair = pair.rename(columns={reference: "reference_action", treatment: "treatment_action"})
        for aggregation, group_columns in specifications:
            if group_columns:
                grouped_iterator = pair.groupby(group_columns, sort=True, observed=True)
            else:
                grouped_iterator = [((), pair)]
            for keys, group in grouped_iterator:
                if not isinstance(keys, tuple):
                    keys = (keys,)
                factor_values = dict(zip(group_columns, keys, strict=True))
                counts = (
                    group.groupby(["reference_action", "treatment_action"], sort=True, observed=True)
                    .size()
                    .rename("count")
                    .reset_index()
                )
                denominator = int(len(group))
                for record in counts.to_dict("records"):
                    rows.append(
                        {
                            "contrast_id": contrast_id,
                            "reference_condition": reference,
                            "treatment_condition": treatment,
                            "interpretation": interpretation,
                            "aggregation": aggregation,
                            "av_profile": factor_values.get("av_profile", "ALL"),
                            "true_hv_profile": factor_values.get("true_hv_profile", "ALL"),
                            "true_delay_nominal_s": factor_values.get("true_delay_nominal_s", np.nan),
                            "reference_action": record["reference_action"],
                            "treatment_action": record["treatment_action"],
                            "changed": int(record["reference_action"] != record["treatment_action"]),
                            "count": int(record["count"]),
                            "denominator": denominator,
                            "proportion": float(record["count"] / denominator) if denominator else np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def decision_sequence_patterns(
    games: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    condition: str = "BU",
) -> pd.DataFrame:
    """Summarise complete executable action sequences for a feedback condition."""

    _require_columns(
        games,
        {
            "run_id",
            "information_condition",
            "av_profile",
            "true_hv_profile",
            "true_delay_nominal_s",
            "final_av_action",
            "final_deferral",
        },
    )
    _require_columns(
        decisions,
        {"run_id", "information_condition", "decision_epoch", "selected_av_action"},
    )
    selected = decisions.loc[decisions["information_condition"] == condition].copy()
    selected = selected.sort_values(["run_id", "decision_epoch"])
    sequence = (
        selected.groupby("run_id", sort=True)
        .agg(
            decision_count=("decision_epoch", "size"),
            first_action=("selected_av_action", "first"),
            last_action=("selected_av_action", "last"),
            action_sequence=("selected_av_action", lambda values: "→".join(values.astype(str))),
        )
        .reset_index()
    )
    factors = games.loc[
        games["information_condition"] == condition,
        [
            "run_id",
            "av_profile",
            "true_hv_profile",
            "true_delay_nominal_s",
            "final_av_action",
            "final_deferral",
        ],
    ]
    sequence = sequence.merge(factors, on="run_id", how="left", validate="one_to_one")
    sequence["sequence_class"] = sequence.apply(_classify_sequence, axis=1)

    rows: list[dict[str, object]] = []
    specifications = (
        ("overall", []),
        ("av_profile", ["av_profile"]),
        ("true_hv_profile", ["true_hv_profile"]),
        ("true_delay", ["true_delay_nominal_s"]),
        ("full_factorial", ["av_profile", "true_hv_profile", "true_delay_nominal_s"]),
    )
    for aggregation, group_columns in specifications:
        if group_columns:
            grouped_iterator = sequence.groupby(group_columns, sort=True, observed=True)
        else:
            grouped_iterator = [((), sequence)]
        for keys, group in grouped_iterator:
            if not isinstance(keys, tuple):
                keys = (keys,)
            factor_values = dict(zip(group_columns, keys, strict=True))
            denominator = int(len(group))
            counts = (
                group.groupby(
                    [
                        "action_sequence",
                        "sequence_class",
                        "decision_count",
                        "first_action",
                        "last_action",
                        "final_av_action",
                        "final_deferral",
                    ],
                    sort=True,
                    observed=True,
                )
                .size()
                .rename("count")
                .reset_index()
            )
            for record in counts.to_dict("records"):
                rows.append(
                    {
                        "information_condition": condition,
                        "aggregation": aggregation,
                        "av_profile": factor_values.get("av_profile", "ALL"),
                        "true_hv_profile": factor_values.get("true_hv_profile", "ALL"),
                        "true_delay_nominal_s": factor_values.get("true_delay_nominal_s", np.nan),
                        **record,
                        "denominator": denominator,
                        "proportion": float(record["count"] / denominator) if denominator else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def belief_trajectory_summary(
    games: pd.DataFrame,
    beliefs: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    condition: str = "BU",
) -> pd.DataFrame:
    """Summarise joint, profile-marginal, and delay-marginal belief learning by epoch."""

    _require_columns(
        games,
        {
            "run_id",
            "information_condition",
            "av_profile",
            "true_hv_profile",
            "true_delay_nominal_s",
        },
    )
    _require_columns(
        beliefs,
        {
            "run_id",
            "decision_epoch",
            "decision_time_s",
            "hv_profile",
            "delay_nominal_s",
            "posterior_probability",
            "true_state",
            "update_opportunity",
            "terminal_only",
        },
    )
    _require_columns(
        decisions,
        {"run_id", "information_condition", "decision_epoch", "prediction_error"},
    )
    factors = games.loc[
        games["information_condition"] == condition,
        ["run_id", "av_profile", "true_hv_profile", "true_delay_nominal_s"],
    ].drop_duplicates("run_id")
    if factors.empty:
        return pd.DataFrame()
    selected_beliefs = beliefs[beliefs["run_id"].isin(set(factors["run_id"]))].copy()
    selected_beliefs = selected_beliefs.merge(factors, on="run_id", how="left", validate="many_to_one")
    probability = selected_beliefs["posterior_probability"].astype(float).clip(lower=0.0)
    selected_beliefs["entropy_component"] = np.where(
        probability > 0,
        -probability * np.log(probability),
        0.0,
    )
    selected_beliefs["true_profile_component"] = np.where(
        selected_beliefs["hv_profile"] == selected_beliefs["true_hv_profile"],
        probability,
        0.0,
    )
    selected_beliefs["true_delay_component"] = np.where(
        np.isclose(
            selected_beliefs["delay_nominal_s"].astype(float),
            selected_beliefs["true_delay_nominal_s"].astype(float),
            rtol=0.0,
            atol=1e-12,
        ),
        probability,
        0.0,
    )
    selected_beliefs["true_joint_component"] = probability * selected_beliefs["true_state"].astype(float)
    snapshots = (
        selected_beliefs.groupby(
            [
                "run_id",
                "decision_epoch",
                "decision_time_s",
                "av_profile",
                "true_hv_profile",
                "true_delay_nominal_s",
            ],
            sort=True,
            observed=True,
        )
        .agg(
            true_joint_probability=("true_joint_component", "sum"),
            true_profile_probability=("true_profile_component", "sum"),
            true_delay_probability=("true_delay_component", "sum"),
            entropy_nats=("entropy_component", "sum"),
            update_opportunity=("update_opportunity", "max"),
            terminal_only=("terminal_only", "max"),
        )
        .reset_index()
    )
    initial = snapshots.loc[snapshots["decision_epoch"] == 0, ["run_id", "true_joint_probability", "entropy_nats"]].rename(
        columns={
            "true_joint_probability": "initial_true_joint_probability",
            "entropy_nats": "initial_entropy_nats",
        }
    )
    snapshots = snapshots.merge(initial, on="run_id", how="left", validate="many_to_one")
    snapshots["true_joint_probability_gain"] = (
        snapshots["true_joint_probability"] - snapshots["initial_true_joint_probability"]
    )
    snapshots["entropy_reduction_nats"] = snapshots["initial_entropy_nats"] - snapshots["entropy_nats"]

    selected_decisions = decisions.loc[decisions["information_condition"] == condition].copy()
    selected_decisions = selected_decisions.merge(factors, on="run_id", how="left", validate="many_to_one")

    specifications = (
        ("overall", []),
        ("av_profile", ["av_profile"]),
        ("true_hv_profile", ["true_hv_profile"]),
        ("true_delay", ["true_delay_nominal_s"]),
        ("full_latent_state", ["true_hv_profile", "true_delay_nominal_s"]),
    )
    rows: list[dict[str, object]] = []
    for aggregation, factor_columns in specifications:
        group_columns = ["decision_epoch", "decision_time_s", "terminal_only", *factor_columns]
        for keys, group in snapshots.groupby(group_columns, sort=True, observed=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            key_map = dict(zip(group_columns, keys, strict=True))
            decision_subset = selected_decisions[
                selected_decisions["decision_epoch"] == key_map["decision_epoch"]
            ]
            for factor in factor_columns:
                value = key_map[factor]
                if factor == "true_delay_nominal_s":
                    decision_subset = decision_subset[np.isclose(decision_subset[factor].astype(float), float(value), rtol=0.0, atol=1e-12)]
                else:
                    decision_subset = decision_subset[decision_subset[factor] == value]
            prediction_eligible = decision_subset[decision_subset["prediction_error"].notna()]
            row: dict[str, object] = {
                "information_condition": condition,
                "aggregation": aggregation,
                "decision_epoch": int(key_map["decision_epoch"]),
                "decision_time_s": float(key_map["decision_time_s"]),
                "snapshot_type": "terminal_report" if int(key_map["terminal_only"]) else "executable_premerge",
                "av_profile": key_map.get("av_profile", "ALL"),
                "true_hv_profile": key_map.get("true_hv_profile", "ALL"),
                "true_delay_nominal_s": key_map.get("true_delay_nominal_s", np.nan),
                "number_at_risk": int(group["run_id"].nunique()),
                "prediction_error_denominator": int(len(prediction_eligible)),
                "prediction_error_rate": (
                    float(prediction_eligible["prediction_error"].mean())
                    if len(prediction_eligible)
                    else np.nan
                ),
            }
            for metric in (
                "true_joint_probability",
                "true_profile_probability",
                "true_delay_probability",
                "entropy_nats",
                "true_joint_probability_gain",
                "entropy_reduction_nats",
            ):
                observed = group[metric].dropna()
                row[f"{metric}_mean"] = float(observed.mean()) if len(observed) else np.nan
                row[f"{metric}_median"] = float(observed.median()) if len(observed) else np.nan
                row[f"{metric}_q25"] = float(observed.quantile(0.25)) if len(observed) else np.nan
                row[f"{metric}_q75"] = float(observed.quantile(0.75)) if len(observed) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def efficiency_control_summary(games: pd.DataFrame) -> pd.DataFrame:
    """Return long-format efficiency and control summaries with explicit denominators."""

    _require_columns(games, {"information_condition", "av_profile", *EFFICIENCY_CONTROL_METRICS})
    rows: list[dict[str, object]] = []
    specifications = (
        ("condition", ["information_condition"]),
        ("condition_by_av_profile", ["information_condition", "av_profile"]),
    )
    for aggregation, group_columns in specifications:
        for keys, group in games.groupby(group_columns, sort=True, observed=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            factors = dict(zip(group_columns, keys, strict=True))
            for metric in EFFICIENCY_CONTROL_METRICS:
                observed = group[metric].dropna().astype(float)
                rows.append(
                    {
                        "aggregation": aggregation,
                        "information_condition": factors.get("information_condition", "ALL"),
                        "av_profile": factors.get("av_profile", "ALL"),
                        "metric": metric,
                        "denominator": int(len(observed)),
                        "mean": float(observed.mean()) if len(observed) else np.nan,
                        "median": float(observed.median()) if len(observed) else np.nan,
                        "q05": float(observed.quantile(0.05)) if len(observed) else np.nan,
                        "q25": float(observed.quantile(0.25)) if len(observed) else np.nan,
                        "q75": float(observed.quantile(0.75)) if len(observed) else np.nan,
                        "q95": float(observed.quantile(0.95)) if len(observed) else np.nan,
                        "nonzero_count": int((observed.abs() > 1e-12).sum()),
                        "nonzero_rate": float((observed.abs() > 1e-12).mean()) if len(observed) else np.nan,
                        "denominator_rule": _metric_denominator_rule(metric),
                    }
                )
    return pd.DataFrame(rows)


def learning_summary(games: pd.DataFrame) -> pd.DataFrame:
    """Describe terminal BU learning by true HV profile and response delay."""

    _require_columns(
        games,
        {
            "information_condition",
            "true_hv_profile",
            "true_delay_nominal_s",
            "terminal_true_state_probability",
            "terminal_entropy_nats",
            "update_opportunities",
            "prediction_opportunity",
            "prediction_error_any",
        },
    )
    bu = games.loc[games["information_condition"] == "BU"].copy()
    rows: list[dict[str, object]] = []
    for (profile, delay), group in bu.groupby(
        ["true_hv_profile", "true_delay_nominal_s"], sort=True, observed=True
    ):
        eligible = group[group["prediction_opportunity"] == 1]
        updated = group[group["update_opportunities"] > 0]
        rows.append(
            {
                "true_hv_profile": profile,
                "true_delay_nominal_s": float(delay),
                "run_count": int(len(group)),
                "runs_with_update_opportunity": int(len(updated)),
                "runs_without_update_opportunity": int(len(group) - len(updated)),
                "terminal_true_state_probability_mean": float(
                    group["terminal_true_state_probability"].mean()
                ),
                "terminal_true_state_probability_median": float(
                    group["terminal_true_state_probability"].median()
                ),
                "terminal_true_state_probability_updated_mean": (
                    float(updated["terminal_true_state_probability"].mean())
                    if len(updated)
                    else np.nan
                ),
                "terminal_entropy_nats_mean": float(
                    group["terminal_entropy_nats"].mean()
                ),
                "terminal_entropy_nats_updated_mean": (
                    float(updated["terminal_entropy_nats"].mean())
                    if len(updated)
                    else np.nan
                ),
                "update_opportunities_mean": float(
                    group["update_opportunities"].mean()
                ),
                "prediction_error_any_denominator": int(len(eligible)),
                "prediction_error_any_rate": (
                    float(eligible["prediction_error_any"].mean())
                    if len(eligible)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _classify_sequence(row: pd.Series) -> str:
    actions = str(row["action_sequence"]).split("→")
    if len(actions) == 1 and actions[0] == "A1":
        return "immediate_merge"
    if all(action == "A3" for action in actions) and int(row["final_deferral"]) == 1:
        return "repeated_wait_final_deferral"
    if actions[0] == "A3" and actions[-1] in {"A1", "A2"}:
        return "wait_then_merge_policy"
    if actions[0] == "A2" and actions[-1] == "A1":
        return "accelerate_then_immediate_merge"
    if all(action == "A2" for action in actions):
        return "repeated_accelerate_to_trigger"
    if actions[0] == "A2" and actions[-1] == "A3":
        return "accelerate_then_final_deferral"
    return "mixed_replanning_sequence"


def _metric_denominator_rule(metric: str) -> str:
    if metric == "initiation_time_s":
        return "runs with merge initiation"
    if metric == "completion_time_s":
        return "runs with completed merge"
    if metric == "waiting_time_s":
        return "runs with merge initiation"
    if metric == "delta_v_a_mps":
        return "all runs; realised end-minus-start AV speed"
    if metric == "temporary_wait_count":
        return "all runs"
    return "all runs; zero values retained"


def _require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Input table is missing required columns: {missing}")


def select_matched_case_examples(
    games: pd.DataFrame,
    scenarios: pd.DataFrame,
    decisions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Select three deterministic matched cases for mechanism-oriented illustration.

    Selection is rule-based rather than hand-picked after visual inspection:
    (1) the largest BU true-state probability gain among FB/BU pairs with the same
    complete executable action sequence (when decisions are supplied), final trigger,
    and at least one BU update; (2) the largest rear-margin improvement
    among cases where BU avoids an FB margin violation; and (3) the largest observed
    rear-margin improvement among OL/FB pairs with different final actions.
    """

    _require_columns(
        games,
        {
            "run_id",
            *MATCH_KEYS,
            "information_condition",
            "final_av_action",
            "final_trigger_time_s",
            "realised_hv_response",
            "merge_completed",
            "final_deferral",
            "min_margin_m",
            "margin_violation",
            "min_ttc_s",
            "terminal_true_state_probability",
            "terminal_entropy_nats",
            "update_opportunities",
            "true_hv_profile",
            "true_delay_nominal_s",
        },
    )
    _require_columns(
        scenarios,
        {
            "scenario_id",
            "rear_gap_initial_m",
            "closing_speed_initial_mps",
            "safety_margin_initial_m",
            "v_a_initial_mps",
            "v_h_initial_mps",
        },
    )
    duplicate_count = int(games.duplicated([*MATCH_KEYS, "information_condition"]).sum())
    if duplicate_count:
        raise ValueError(f"Duplicate matched design cell count: {duplicate_count}")

    metrics = [
        "run_id",
        "final_av_action",
        "final_trigger_time_s",
        "realised_hv_response",
        "merge_completed",
        "final_deferral",
        "min_margin_m",
        "margin_violation",
        "min_ttc_s",
        "terminal_true_state_probability",
        "terminal_entropy_nats",
        "update_opportunities",
    ]
    wide = games.set_index([*MATCH_KEYS, "information_condition"])[metrics].unstack("information_condition")

    selections: list[tuple[str, str, str, str, tuple[object, ...]]] = []

    fb_trigger = wide[("final_trigger_time_s", "FB")]
    bu_trigger = wide[("final_trigger_time_s", "BU")]
    same_trigger = (
        (fb_trigger.isna() & bu_trigger.isna())
        | np.isclose(fb_trigger.astype(float), bu_trigger.astype(float), rtol=0.0, atol=1e-12, equal_nan=True)
    )
    same_sequence = pd.Series(True, index=wide.index)
    if decisions is not None:
        _require_columns(
            decisions,
            {"run_id", "information_condition", "decision_epoch", "selected_av_action"},
        )
        sequence = (
            decisions.sort_values(["run_id", "decision_epoch"])
            .groupby("run_id", sort=True)["selected_av_action"]
            .agg(lambda values: "→".join(values.astype(str)))
            .rename("action_sequence")
            .reset_index()
        )
        sequence = sequence.merge(
            games[["run_id", *MATCH_KEYS, "information_condition"]],
            on="run_id",
            how="left",
            validate="one_to_one",
        )
        sequence_wide = sequence.pivot(
            index=list(MATCH_KEYS),
            columns="information_condition",
            values="action_sequence",
        )
        same_sequence = sequence_wide["FB"] == sequence_wide["BU"]
        same_sequence = same_sequence.reindex(wide.index).fillna(False)
    same_policy = (
        (wide[("final_av_action", "BU")] == wide[("final_av_action", "FB")])
        & same_trigger
        & same_sequence
        & (wide[("update_opportunities", "BU")] > 0)
    )
    learning_gain = (
        wide[("terminal_true_state_probability", "BU")]
        - wide[("terminal_true_state_probability", "FB")]
    )
    learning_index = learning_gain[same_policy].idxmax()
    selections.append(
        (
            "CASE01",
            "Learning without final-action change",
            "Maximum BU true-state probability gain among matched FB/BU runs with the same complete action sequence and trigger",
            "FB_vs_BU",
            learning_index,
        )
    )

    avoided = (
        (wide[("margin_violation", "FB")] == 1)
        & (wide[("margin_violation", "BU")] == 0)
    )
    margin_gain = wide[("min_margin_m", "BU")] - wide[("min_margin_m", "FB")]
    avoided_index = margin_gain[avoided].idxmax()
    selections.append(
        (
            "CASE02",
            "BU avoids an FB rear-margin violation",
            "Largest matched BU-minus-FB realised minimum-margin improvement among avoided violations",
            "FB_vs_BU",
            avoided_index,
        )
    )

    changed = wide[("final_av_action", "FB")] != wide[("final_av_action", "OL")]
    replan_gain = wide[("min_margin_m", "FB")] - wide[("min_margin_m", "OL")]
    eligible_replan = changed & replan_gain.notna()
    if eligible_replan.any():
        replan_index = replan_gain[eligible_replan].idxmax()
    else:
        replan_index = changed[changed].index[0]
    selections.append(
        (
            "CASE03",
            "Physical feedback changes the frozen open-loop policy",
            "Largest observed FB-minus-OL realised minimum-margin improvement among matched final-action changes",
            "OL_vs_FB",
            replan_index,
        )
    )

    game_index = games.set_index([*MATCH_KEYS, "information_condition"])
    scenario_index = scenarios.set_index("scenario_id")
    rows: list[dict[str, object]] = []
    for case_id, title, rule, comparison, match_index in selections:
        scenario_id, av_profile, true_latent_state_id = match_index
        conditions = ("FB", "BU") if comparison == "FB_vs_BU" else ("OL", "FB")
        scenario = scenario_index.loc[scenario_id]
        for condition in conditions:
            run = game_index.loc[(scenario_id, av_profile, true_latent_state_id, condition)]
            rows.append(
                {
                    "case_id": case_id,
                    "case_title": title,
                    "selection_rule": rule,
                    "comparison": comparison,
                    "condition": condition,
                    "run_id": run["run_id"],
                    "scenario_id": scenario_id,
                    "av_profile": av_profile,
                    "true_latent_state_id": true_latent_state_id,
                    "true_hv_profile": run["true_hv_profile"],
                    "true_delay_nominal_s": float(run["true_delay_nominal_s"]),
                    "v_a_initial_mps": float(scenario["v_a_initial_mps"]),
                    "v_h_initial_mps": float(scenario["v_h_initial_mps"]),
                    "rear_gap_initial_m": float(scenario["rear_gap_initial_m"]),
                    "closing_speed_initial_mps": float(scenario["closing_speed_initial_mps"]),
                    "safety_margin_initial_m": float(scenario["safety_margin_initial_m"]),
                    "final_av_action": run["final_av_action"],
                    "final_trigger_time_s": run["final_trigger_time_s"],
                    "realised_hv_response": run["realised_hv_response"],
                    "merge_completed": int(run["merge_completed"]),
                    "final_deferral": int(run["final_deferral"]),
                    "min_margin_m": run["min_margin_m"],
                    "margin_violation": int(run["margin_violation"]),
                    "min_ttc_s": run["min_ttc_s"],
                    "terminal_true_state_probability": float(run["terminal_true_state_probability"]),
                    "terminal_entropy_nats": float(run["terminal_entropy_nats"]),
                    "update_opportunities": int(run["update_opportunities"]),
                }
            )
    return pd.DataFrame(rows)
