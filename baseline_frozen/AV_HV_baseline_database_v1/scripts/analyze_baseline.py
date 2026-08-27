from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.analysis import (
    MATCH_KEYS,
    action_distribution,
    belief_trajectory_summary,
    condition_summary,
    decision_sequence_patterns,
    efficiency_control_summary,
    final_action_transitions,
    hv_response_distribution,
    learning_summary,
    matched_contrasts,
    select_matched_case_examples,
)
from av_hv_sim.config import load_config
from av_hv_sim.identity import sha256_file
from av_hv_sim.metadata import write_json
from av_hv_sim.validation import validate_database_directory


ACTION_COLOURS = {"A1": "#0072B2", "A2": "#E69F00", "A3": "#6A6A6A"}
HV_RESPONSE_COLOURS = {"H1": "#009E73", "H2": "#56B4E9", "H3": "#D55E00"}
CONDITION_COLOURS = {"CI": "#0072B2", "OL": "#6A6A6A", "FB": "#E69F00", "BU": "#009E73"}
OUTCOME_COLOURS = {
    "merge_completed": "#009E73",
    "margin_violation": "#D55E00",
    "critical_ttc": "#CC79A7",
    "conflict": "#000000",
}
OUTCOME_LABELS = {
    "merge_completed": "Merge completed",
    "margin_violation": "Margin violation",
    "critical_ttc": "Critical TTC",
    "conflict": "Conflict",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate descriptive tables, sequential diagnostics, matched contrasts, "
            "belief trajectories, and case figures from the frozen baseline database."
        )
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "baseline")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config" / "frozen_config.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "analysis")
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip relational validation only when it has already been completed separately.",
    )
    return parser.parse_args()


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.12g",
        na_rep="",
    )


def _stratified_summary(games: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "information_condition",
        "av_profile",
        "true_hv_profile",
        "true_delay_nominal_s",
    ]
    rows = []
    for keys, group in games.groupby(group_columns, sort=True, observed=True):
        row = dict(zip(group_columns, keys, strict=True))
        row["run_count"] = len(group)
        for metric in (
            "merge_completed",
            "final_deferral",
            "margin_violation",
            "critical_ttc",
            "conflict",
        ):
            row[f"{metric}_rate"] = group[metric].mean()
        for metric in (
            "initiation_time_s",
            "completion_time_s",
            "waiting_time_s",
            "temporary_wait_count",
            "delta_v_a_mps",
            "min_margin_m",
            "min_ttc_s",
            "av_control_effort_m2_s3",
            "hv_control_effort_m2_s3",
            "terminal_true_state_probability",
            "terminal_entropy_nats",
        ):
            observed = group[metric].dropna()
            row[f"{metric}_denominator"] = len(observed)
            row[f"{metric}_median"] = observed.median() if len(observed) else np.nan
            row[f"{metric}_q05"] = observed.quantile(0.05) if len(observed) else np.nan
            row[f"{metric}_q25"] = observed.quantile(0.25) if len(observed) else np.nan
            row[f"{metric}_q75"] = observed.quantile(0.75) if len(observed) else np.nan
            row[f"{metric}_q95"] = observed.quantile(0.95) if len(observed) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _matched_wide(games: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "final_av_action",
        "final_trigger_time_s",
        "realised_hv_response",
        "merge_completed",
        "final_deferral",
        "margin_violation",
        "critical_ttc",
        "conflict",
        "initiation_time_s",
        "completion_time_s",
        "waiting_time_s",
        "temporary_wait_count",
        "delta_v_a_mps",
        "min_margin_m",
        "min_ttc_s",
        "av_control_effort_m2_s3",
        "hv_control_effort_m2_s3",
        "terminal_true_state_probability",
        "terminal_entropy_nats",
    ]
    wide = games.set_index([*MATCH_KEYS, "information_condition"])[metrics].unstack(
        "information_condition"
    )
    wide.columns = [f"{metric}__{condition}" for metric, condition in wide.columns]
    return wide.reset_index()


def _read_condition_beliefs(path: Path, condition: str) -> pd.DataFrame:
    usecols = [
        "run_id",
        "decision_epoch",
        "decision_time_s",
        "hv_profile",
        "delay_nominal_s",
        "posterior_probability",
        "true_state",
        "update_opportunity",
        "terminal_only",
    ]
    pieces: list[pd.DataFrame] = []
    suffix = f"__{condition}"
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=250_000):
        selected = chunk[chunk["run_id"].str.endswith(suffix)]
        if not selected.empty:
            pieces.append(selected)
    return pd.concat(pieces, ignore_index=True)


def _read_selected_trajectories(path: Path, run_ids: set[str]) -> pd.DataFrame:
    usecols = [
        "run_id",
        "time_s",
        "rear_gap_m",
        "required_gap_m",
        "safety_margin_m",
        "exposure",
    ]
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=250_000):
        selected = chunk[chunk["run_id"].isin(run_ids)]
        if not selected.empty:
            pieces.append(selected)
    return pd.concat(pieces, ignore_index=True)


def _save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png, pdf]


def _plot_action_distribution(
    distribution: pd.DataFrame, config: dict, output: Path
) -> list[Path]:
    profiles = config["experiment"]["av_profile_order"]
    conditions = config["experiment"]["information_condition_order"]
    actions = config["av_actions"]["order"]
    fig, axes = plt.subplots(1, len(profiles), figsize=(10.8, 3.6), sharey=True)
    for axis, profile in zip(axes, profiles, strict=True):
        subset = distribution[distribution["av_profile"] == profile]
        bottom = np.zeros(len(conditions))
        for action in actions:
            indexed = subset[subset["final_av_action"] == action].set_index(
                "information_condition"
            )["proportion"]
            values = np.array([indexed.get(condition, 0.0) for condition in conditions])
            axis.bar(
                conditions,
                values,
                bottom=bottom,
                color=ACTION_COLOURS[action],
                edgecolor="white",
                linewidth=0.6,
                label=action,
            )
            bottom += values
        axis.set_title(profile.replace("_", " ").title(), fontsize=10)
        axis.set_ylim(0, 1)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Proportion of runs")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.78, wspace=0.18)
    return _save_figure(fig, output / "figure_1_action_distribution")


def _plot_outcomes(games: pd.DataFrame, config: dict, output: Path) -> list[Path]:
    conditions = config["experiment"]["information_condition_order"]
    metrics = list(OUTCOME_COLOURS)
    means = games.groupby("information_condition", observed=True)[metrics].mean()
    x = np.arange(len(conditions))
    width = 0.19
    fig, axis = plt.subplots(figsize=(7.4, 4.0))
    for index, metric in enumerate(metrics):
        values = [means.loc[condition, metric] for condition in conditions]
        offset = (index - (len(metrics) - 1) / 2) * width
        axis.bar(
            x + offset,
            values,
            width,
            label=OUTCOME_LABELS[metric],
            color=OUTCOME_COLOURS[metric],
        )
    axis.set_xticks(x, conditions)
    axis.set_ylabel("Proportion of runs")
    axis.set_ylim(0, max(0.05, axis.get_ylim()[1]))
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, fontsize=8)
    return _save_figure(fig, output / "figure_2_safety_efficiency_outcomes")


def _plot_learning(learning: pd.DataFrame, config: dict, output: Path) -> list[Path]:
    profiles = config["experiment"]["hv_profile_order"]
    delays = config["experiment"]["delay_order_s"]
    pivot = learning.pivot(
        index="true_hv_profile",
        columns="true_delay_nominal_s",
        values="terminal_true_state_probability_mean",
    ).reindex(index=profiles, columns=delays)
    values = pivot.to_numpy(dtype=float)
    fig, axis = plt.subplots(figsize=(5.8, 3.8))
    image = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(delays)), [f"{delay:.2f}" for delay in delays])
    axis.set_yticks(range(len(profiles)), [value.title() for value in profiles])
    axis.set_xlabel("True nominal response delay (s)")
    axis.set_ylabel("True HV profile")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            colour = "white" if value < 0.55 else "black"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=colour)
    colourbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colourbar.set_label("Mean terminal true-state probability")
    return _save_figure(fig, output / "figure_3_bu_learning")


def _plot_binary_contrasts(contrasts: pd.DataFrame, output: Path) -> list[Path]:
    binary = contrasts[contrasts["metric_type"] == "binary"].copy()
    contrast_order = ["BU_minus_FB", "FB_minus_OL", "CI_minus_BU"]
    contrast_labels = {
        "BU_minus_FB": "BU - FB",
        "FB_minus_OL": "FB - OL",
        "CI_minus_BU": "CI - BU",
    }
    metric_order = [
        "merge_completed",
        "final_deferral",
        "margin_violation",
        "critical_ttc",
        "conflict",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True)
    for axis, contrast_id in zip(axes, contrast_order, strict=True):
        subset = binary[binary["contrast_id"] == contrast_id].set_index("metric")
        values = np.array([subset.loc[metric, "mean_difference"] for metric in metric_order])
        colours = ["#0072B2" if value >= 0 else "#D55E00" for value in values]
        axis.barh(range(len(metric_order)), values, color=colours)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(contrast_labels[contrast_id], fontsize=10)
        axis.grid(axis="x", color="#D9D9D9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    metric_labels = {
        "merge_completed": "Merge completed",
        "final_deferral": "Final deferral",
        "margin_violation": "Margin violation",
        "critical_ttc": "Critical TTC",
        "conflict": "Conflict",
    }
    axes[0].set_yticks(range(len(metric_order)), [metric_labels[metric] for metric in metric_order])
    axes[1].set_xlabel("Treatment minus reference proportion")
    fig.subplots_adjust(wspace=0.15)
    return _save_figure(fig, output / "figure_4_matched_binary_contrasts")


def _plot_hv_response_distribution(
    distribution: pd.DataFrame, config: dict, output: Path
) -> list[Path]:
    conditions = config["experiment"]["information_condition_order"]
    profiles = config["experiment"]["hv_profile_order"]
    responses = config["hv_actions"]["order"]
    aggregated = (
        distribution.groupby(
            ["information_condition", "true_hv_profile", "realised_hv_response"],
            sort=True,
            observed=True,
        )["count"]
        .sum()
        .reset_index()
    )
    aggregated["denominator"] = aggregated.groupby(
        ["information_condition", "true_hv_profile"], observed=True
    )["count"].transform("sum")
    aggregated["proportion"] = aggregated["count"] / aggregated["denominator"]
    fig, axes = plt.subplots(1, len(profiles), figsize=(10.8, 3.6), sharey=True)
    for axis, profile in zip(axes, profiles, strict=True):
        subset = aggregated[aggregated["true_hv_profile"] == profile]
        bottom = np.zeros(len(conditions))
        for response in responses:
            indexed = subset[subset["realised_hv_response"] == response].set_index(
                "information_condition"
            )["proportion"]
            values = np.array([indexed.get(condition, 0.0) for condition in conditions])
            axis.bar(
                conditions,
                values,
                bottom=bottom,
                color=HV_RESPONSE_COLOURS[response],
                edgecolor="white",
                linewidth=0.6,
                label=response,
            )
            bottom += values
        axis.set_title(f"True HV: {profile.title()}", fontsize=10)
        axis.set_ylim(0, 1)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Proportion of realised responses")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.78, wspace=0.18)
    return _save_figure(fig, output / "figure_5_hv_response_distribution")


def _plot_transition_matrices(transitions: pd.DataFrame, output: Path) -> list[Path]:
    contrast_order = ["FB_minus_OL", "BU_minus_FB", "CI_minus_BU"]
    titles = {"FB_minus_OL": "OL → FB", "BU_minus_FB": "FB → BU", "CI_minus_BU": "BU → CI"}
    actions = ["A1", "A2", "A3"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))
    for axis, contrast_id in zip(axes, contrast_order, strict=True):
        subset = transitions[
            (transitions["contrast_id"] == contrast_id)
            & (transitions["aggregation"] == "overall")
        ]
        matrix = (
            subset.pivot(index="reference_action", columns="treatment_action", values="count")
            .reindex(index=actions, columns=actions)
            .fillna(0)
        )
        denominator = int(subset["denominator"].max())
        proportions = matrix.to_numpy(dtype=float) / denominator
        image = axis.imshow(proportions, vmin=0, vmax=1, cmap="Blues", aspect="equal")
        axis.set_xticks(range(3), actions)
        axis.set_yticks(range(3), actions)
        axis.set_xlabel("Treatment action")
        axis.set_ylabel("Reference action")
        axis.set_title(titles[contrast_id], fontsize=10)
        for row in range(3):
            for column in range(3):
                count = int(matrix.iloc[row, column])
                proportion = proportions[row, column]
                colour = "white" if proportion > 0.45 else "black"
                axis.text(column, row, f"{count}\n({proportion:.1%})", ha="center", va="center", fontsize=8, color=colour)
    colourbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.03)
    colourbar.set_label("Share of matched pairs")
    return _save_figure(fig, output / "figure_6_final_action_transitions")


def _plot_belief_trajectories(summary: pd.DataFrame, output: Path) -> list[Path]:
    overall = summary[
        (summary["aggregation"] == "overall")
        & (summary["snapshot_type"] == "executable_premerge")
    ].sort_values("decision_epoch")
    epochs = overall["decision_epoch"].to_numpy()
    times = overall["decision_time_s"].to_numpy()
    n_at_risk = overall["number_at_risk"].astype(int).to_numpy()
    tick_labels = [f"{int(epoch)}\n{n:,}" for epoch, n in zip(epochs, n_at_risk, strict=True)]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    axis = axes[0, 0]
    axis.plot(times, overall["true_joint_probability_mean"], marker="o", label="Mean")
    axis.plot(times, overall["true_joint_probability_median"], marker="s", linestyle="--", label="Median")
    axis.set_ylabel("True joint-state probability")
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, fontsize=8)

    axis = axes[0, 1]
    axis.plot(times, overall["true_profile_probability_mean"], marker="o", label="True profile mean")
    axis.plot(times, overall["true_profile_probability_median"], marker="o", linestyle="--", label="True profile median")
    axis.plot(times, overall["true_delay_probability_mean"], marker="s", label="True delay mean")
    axis.plot(times, overall["true_delay_probability_median"], marker="s", linestyle="--", label="True delay median")
    axis.set_ylabel("Marginal posterior probability")
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, fontsize=7, ncol=2)

    axis = axes[1, 0]
    axis.plot(times, overall["entropy_nats_mean"], marker="o", label="Mean")
    axis.plot(times, overall["entropy_nats_median"], marker="s", linestyle="--", label="Median")
    axis.set_ylabel("Belief entropy (nats)")
    axis.set_xlabel("Decision epoch and active runs")

    axis = axes[1, 1]
    axis.plot(times, overall["prediction_error_rate"], marker="o")
    axis.set_ylabel("Epoch-level prediction-error rate")
    axis.set_ylim(0, max(0.01, float(np.nanmax(overall["prediction_error_rate"])) * 1.15))
    axis.set_xlabel("Decision epoch and active runs")

    for axis in axes.ravel():
        axis.set_xticks(times, tick_labels, fontsize=7)
        axis.grid(color="#D9D9D9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("BU belief learning before merge initiation", fontsize=11)
    fig.text(0.5, 0.015, "Second line under each epoch is the number of active pre-merge runs.", ha="center", fontsize=8)
    fig.subplots_adjust(hspace=0.28, wspace=0.23, top=0.92, bottom=0.11)
    return _save_figure(fig, output / "figure_7_bu_belief_trajectories")


def _plot_efficiency_control(summary: pd.DataFrame, config: dict, output: Path) -> list[Path]:
    conditions = config["experiment"]["information_condition_order"]
    profiles = config["experiment"]["av_profile_order"]
    selected = summary[summary["aggregation"] == "condition_by_av_profile"]
    panels = [
        ("initiation_time_s", "Median initiation time (s)", "median"),
        ("completion_time_s", "Median completion time (s)", "median"),
        ("waiting_time_s", "Median waiting time to initiation (s)", "median"),
        ("av_control_effort_m2_s3", "Share with non-zero AV control effort", "nonzero_rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    x = np.arange(len(conditions))
    width = 0.24
    for axis, (metric, label, value_column) in zip(axes.ravel(), panels, strict=True):
        subset = selected[selected["metric"] == metric]
        for index, profile in enumerate(profiles):
            indexed = subset[subset["av_profile"] == profile].set_index("information_condition")[value_column]
            values = [indexed.get(condition, np.nan) for condition in conditions]
            axis.bar(x + (index - 1) * width, values, width, label=profile.replace("_", " ").title())
        axis.set_xticks(x, conditions)
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.015, "Blank bars indicate that the metric has no eligible runs; see the table denominators.", ha="center", fontsize=8)
    fig.subplots_adjust(top=0.90, bottom=0.09, hspace=0.32, wspace=0.24)
    return _save_figure(fig, output / "figure_8_efficiency_control_outcomes")


def _belief_case_series(beliefs: pd.DataFrame, run_id: str) -> pd.DataFrame:
    subset = beliefs[beliefs["run_id"] == run_id].copy()
    if subset.empty:
        return pd.DataFrame(columns=["decision_time_s", "true_state_probability"])
    result = (
        subset.assign(component=subset["posterior_probability"] * subset["true_state"])
        .groupby(["decision_epoch", "decision_time_s"], sort=True, observed=True)["component"]
        .sum()
        .rename("true_state_probability")
        .reset_index()
    )
    return result


def _plot_case_examples(
    cases: pd.DataFrame,
    decisions: pd.DataFrame,
    beliefs: pd.DataFrame,
    trajectories: pd.DataFrame,
    output: Path,
) -> list[Path]:
    case_ids = cases["case_id"].drop_duplicates().tolist()
    fig, axes = plt.subplots(len(case_ids), 2, figsize=(11.4, 9.4), squeeze=False)
    for row_index, case_id in enumerate(case_ids):
        case = cases[cases["case_id"] == case_id]
        first = case.iloc[0]
        gap_axis = axes[row_index, 0]
        belief_axis = axes[row_index, 1]
        sequence_lines = []
        for record in case.itertuples(index=False):
            condition = record.condition
            colour = CONDITION_COLOURS[condition]
            trajectory = trajectories[trajectories["run_id"] == record.run_id].sort_values("time_s")
            gap_axis.plot(
                trajectory["time_s"],
                trajectory["rear_gap_m"],
                color=colour,
                linewidth=1.6,
                label=f"{condition} rear gap",
            )
            gap_axis.plot(
                trajectory["time_s"],
                trajectory["required_gap_m"],
                color=colour,
                linewidth=1.0,
                linestyle="--",
                label=f"{condition} required gap",
            )
            decision = decisions[decisions["run_id"] == record.run_id].sort_values("decision_epoch")
            sequence = " → ".join(
                f"{action}@{time:.1f}s"
                for action, time in zip(
                    decision["selected_av_action"],
                    decision["decision_time_s"],
                    strict=True,
                )
            )
            sequence_lines.append(
                f"{condition}: {sequence}; HV={record.realised_hv_response}; final={record.final_av_action}"
            )
            belief_series = _belief_case_series(beliefs, record.run_id)
            belief_axis.plot(
                belief_series["decision_time_s"],
                belief_series["true_state_probability"],
                marker="o",
                color=colour,
                label=condition,
            )
        gap_axis.set_ylabel("Rear / required gap (m)")
        gap_axis.set_xlabel("Time (s)")
        gap_axis.grid(color="#D9D9D9", linewidth=0.6)
        gap_axis.set_axisbelow(True)
        gap_axis.spines[["top", "right"]].set_visible(False)
        gap_axis.legend(frameon=False, fontsize=7, ncol=2)
        gap_axis.text(
            0.01,
            0.02,
            "\n".join(sequence_lines),
            transform=gap_axis.transAxes,
            fontsize=6.7,
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
        )

        belief_axis.set_ylim(0, 1.02)
        belief_axis.set_ylabel("Posterior probability of true joint state")
        belief_axis.set_xlabel("Decision time (s)")
        belief_axis.grid(color="#D9D9D9", linewidth=0.6)
        belief_axis.set_axisbelow(True)
        belief_axis.spines[["top", "right"]].set_visible(False)
        belief_axis.legend(frameon=False, fontsize=8)

        row_title = (
            f"{case_id}: {first['case_title']}\n"
            f"{first['scenario_id']} | AV={str(first['av_profile']).replace('_', ' ')} | "
            f"true={first['true_hv_profile']}/{first['true_delay_nominal_s']:.2f} s | "
            f"initial gap={first['rear_gap_initial_m']:.2f} m | "
            f"closing={first['closing_speed_initial_mps']:.2f} m/s"
        )
        gap_axis.set_title(row_title, loc="left", fontsize=8.5, pad=7)
    fig.subplots_adjust(hspace=0.55, wspace=0.24, top=0.98)
    return _save_figure(fig, output / "figure_9_matched_case_examples")


def main() -> int:
    args = parse_args()
    data_directory = args.data.resolve()
    output = args.output.resolve()
    tables_directory = output / "tables"
    figures_directory = output / "figures"
    config = load_config(args.config.resolve())
    if not args.skip_validation:
        report = validate_database_directory(data_directory, config)
        if not report.passed:
            print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
            return 1

    specs = config["output_tables"]
    games_path = data_directory / specs["game_instances"]["filename"]
    scenarios_path = data_directory / specs["scenarios"]["filename"]
    decisions_path = data_directory / specs["decisions"]["filename"]
    beliefs_path = data_directory / specs["beliefs"]["filename"]
    trajectories_path = data_directory / specs["trajectories"]["filename"]

    games = pd.read_csv(games_path)
    scenarios = pd.read_csv(scenarios_path)
    decisions = pd.read_csv(decisions_path)
    bu_beliefs = _read_condition_beliefs(beliefs_path, "BU")

    tables = {
        "condition_summary.csv": condition_summary(games),
        "action_distribution.csv": action_distribution(games),
        "matched_contrasts.csv": matched_contrasts(games),
        "bu_learning_summary.csv": learning_summary(games),
        "stratified_outcome_summary.csv": _stratified_summary(games),
        "matched_primary_pairs.csv": _matched_wide(games),
        "hv_response_distribution.csv": hv_response_distribution(
            games, response_order=config["hv_actions"]["order"]
        ),
        "final_action_transitions.csv": final_action_transitions(games),
        "bu_decision_sequence_patterns.csv": decision_sequence_patterns(
            games, decisions, condition="BU"
        ),
        "bu_belief_trajectories.csv": belief_trajectory_summary(
            games, bu_beliefs, decisions, condition="BU"
        ),
        "efficiency_control_summary.csv": efficiency_control_summary(games),
        "matched_case_examples.csv": select_matched_case_examples(games, scenarios, decisions),
    }

    written: list[Path] = []
    for filename, frame in tables.items():
        path = tables_directory / filename
        _write_frame(frame, path)
        written.append(path)

    written.extend(
        _plot_action_distribution(tables["action_distribution.csv"], config, figures_directory)
    )
    written.extend(_plot_outcomes(games, config, figures_directory))
    written.extend(_plot_learning(tables["bu_learning_summary.csv"], config, figures_directory))
    written.extend(_plot_binary_contrasts(tables["matched_contrasts.csv"], figures_directory))
    written.extend(
        _plot_hv_response_distribution(
            tables["hv_response_distribution.csv"], config, figures_directory
        )
    )
    written.extend(
        _plot_transition_matrices(tables["final_action_transitions.csv"], figures_directory)
    )
    written.extend(
        _plot_belief_trajectories(tables["bu_belief_trajectories.csv"], figures_directory)
    )
    written.extend(
        _plot_efficiency_control(
            tables["efficiency_control_summary.csv"], config, figures_directory
        )
    )

    case_run_ids = set(tables["matched_case_examples.csv"]["run_id"])
    case_trajectories = _read_selected_trajectories(trajectories_path, case_run_ids)
    case_conditions = {run_id.rsplit("__", 1)[-1] for run_id in case_run_ids}
    case_belief_pieces = [
        _read_condition_beliefs(beliefs_path, condition) for condition in sorted(case_conditions)
    ]
    case_beliefs = pd.concat(case_belief_pieces, ignore_index=True)
    case_beliefs = case_beliefs[case_beliefs["run_id"].isin(case_run_ids)]
    written.extend(
        _plot_case_examples(
            tables["matched_case_examples.csv"],
            decisions[decisions["run_id"].isin(case_run_ids)],
            case_beliefs,
            case_trajectories,
            figures_directory,
        )
    )

    manifest = {
        "analysis_version": "1.1.0",
        "analysis_scope": (
            "descriptive summaries, preregistered matched contrasts, HV-response support, "
            "policy sequences, action transitions, BU belief trajectories, efficiency/control "
            "outcomes, and three deterministic matched case examples"
        ),
        "inferential_tests": None,
        "sensitivity_or_robustness": None,
        "input_game_instances_sha256": sha256_file(games_path),
        "input_decisions_sha256": sha256_file(decisions_path),
        "input_beliefs_sha256": sha256_file(beliefs_path),
        "input_trajectories_sha256": sha256_file(trajectories_path),
        "files": {
            path.relative_to(output).as_posix(): {
                "byte_size": path.stat().st_size,
                "file_sha256": sha256_file(path),
            }
            for path in sorted(written)
        },
    }
    write_json(output / "analysis_manifest.json", manifest)
    print(f"Analysis complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
