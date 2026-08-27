#!/usr/bin/env python3
"""Build reader-facing AAP-style result figures without rerunning the simulator.

The script reads the frozen baseline and validated sensitivity outputs from the
final cleaned release. It creates derived publication figures, source-data CSVs,
and a figure inventory. Intervals are descriptive distributions across the
finite designed scenario bank or across the ten fixed stochastic seeds; they are
not population confidence intervals.
"""
from __future__ import annotations

import gzip
import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT = Path(__file__).resolve()
RELEASE_ROOT = SCRIPT.parents[2]
BASE_ROOT = RELEASE_ROOT / "baseline_frozen" / "AV_HV_baseline_database_v1"
SENS_ROOT = RELEASE_ROOT / "sensitivity_extension"
BASE_TABLES = BASE_ROOT / "analysis" / "tables"
BASE_DATA = BASE_ROOT / "data" / "baseline"
SENS_TABLES = SENS_ROOT / "analysis" / "sensitivity" / "tables"
OUT = SENS_ROOT / "analysis" / "publication_figures"
SRC = OUT / "source_data"
OUT.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_figure_alias(source_stem: str, target_dir: Path, target_stem: str) -> None:
    """Copy a rendered figure so its named aliases are byte-identical."""

    target_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        shutil.copyfile(OUT / f"{source_stem}{suffix}", target_dir / f"{target_stem}{suffix}")


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def load_baseline_pairs() -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = read_csv(BASE_TABLES / "matched_primary_pairs.csv")
    scenarios = read_csv(BASE_DATA / "scenarios.csv")
    return pairs, scenarios


def overall_bu_fb_action_change_rate(pairs: pd.DataFrame) -> float:
    return float((pairs["final_av_action__BU"] != pairs["final_av_action__FB"]).mean())


def figure_r1_primary_matched_effects() -> None:
    pairs, _ = load_baseline_pairs()
    contrasts = [
        ("BU_minus_FB", "BU - FB", "BU", "FB"),
        ("FB_minus_OL", "FB - OL", "FB", "OL"),
        ("CI_minus_BU", "CI - BU", "CI", "BU"),
    ]
    metrics = [
        ("merge_completed", "Merge completion"),
        ("final_deferral", "Final deferral"),
        ("margin_violation", "Rear-margin violation"),
    ]
    rows = []
    for metric, metric_label in metrics:
        for cid, label, trt, ref in contrasts:
            d = (pairs[f"{metric}__{trt}"] - pairs[f"{metric}__{ref}"]).astype(float) * 100.0
            scen = pd.DataFrame({"scenario_id": pairs.scenario_id, "difference_pp": d}).groupby("scenario_id", as_index=False).difference_pp.mean()
            q05, q25, q75, q95 = scen["difference_pp"].quantile([0.05, 0.25, 0.75, 0.95]).tolist()
            rows.append({
                "metric": metric,
                "metric_label": metric_label,
                "contrast_id": cid,
                "contrast_label": label,
                "overall_difference_pp": float(d.mean()),
                "scenario_q05_pp": float(q05),
                "scenario_q25_pp": float(q25),
                "scenario_q75_pp": float(q75),
                "scenario_q95_pp": float(q95),
                "matched_run_pairs": int(d.notna().sum()),
                "scenario_count": int(len(scen)),
            })
    src = pd.DataFrame(rows)
    src.to_csv(SRC / "figure_r1_primary_matched_effects.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    y = np.arange(len(contrasts))
    for ax, (metric, metric_label) in zip(axes, metrics):
        d = src[src.metric == metric].set_index("contrast_id").loc[[c[0] for c in contrasts]].reset_index()
        ax.axvline(0, linewidth=0.8)
        for i, r in d.iterrows():
            ax.hlines(i, r.scenario_q05_pp, r.scenario_q95_pp, linewidth=1.0)
            ax.hlines(i, r.scenario_q25_pp, r.scenario_q75_pp, linewidth=3.0)
            ax.plot(r.overall_difference_pp, i, marker="o", markersize=5)
        ax.set_title(metric_label)
        ax.set_xlabel("Difference (percentage points)")
        ax.grid(axis="x", alpha=0.2)
        ax.set_yticks(y)
        ax.set_yticklabels([c[1] for c in contrasts])
        ax.invert_yaxis()
    fig.suptitle("Primary matched effects across the designed baseline scenario bank")
    fig.text(0.5, 0.01, "Point = overall matched difference; thick line = scenario-level IQR; thin line = 5th-95th percentile. Not a population confidence interval.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, "figure_r1_primary_matched_effects")


def figure_r2_state_response_map() -> None:
    gi = read_csv(BASE_DATA / "game_instances.csv", usecols=["scenario_id", "av_profile", "true_latent_state_id", "information_condition", "final_av_action"])
    sc = read_csv(BASE_DATA / "scenarios.csv", usecols=["scenario_id", "closing_speed_initial_mps", "safety_margin_initial_m"])
    fb = gi[gi.information_condition == "FB"].rename(columns={"final_av_action": "action_fb"})
    bu = gi[gi.information_condition == "BU"].rename(columns={"final_av_action": "action_bu"})
    key = ["scenario_id", "av_profile", "true_latent_state_id"]
    m = fb[key + ["action_fb"]].merge(bu[key + ["action_bu"]], on=key, validate="one_to_one")
    m["action_changed"] = (m.action_fb != m.action_bu).astype(float)
    scenario_rate = m.groupby(["scenario_id", "av_profile"], as_index=False).action_changed.mean().merge(sc, on="scenario_id", validate="many_to_one")

    x_edges = np.linspace(sc.closing_speed_initial_mps.min(), sc.closing_speed_initial_mps.max(), 6)
    y_edges = np.linspace(sc.safety_margin_initial_m.min(), sc.safety_margin_initial_m.max(), 6)
    scenario_rate["closing_bin"] = pd.cut(scenario_rate.closing_speed_initial_mps, x_edges, include_lowest=True)
    scenario_rate["margin_bin"] = pd.cut(scenario_rate.safety_margin_initial_m, y_edges, include_lowest=True)
    grouped = scenario_rate.groupby(["av_profile", "margin_bin", "closing_bin"], observed=False).agg(action_change_rate=("action_changed", "mean"), scenario_n=("scenario_id", "nunique")).reset_index()
    grouped.to_csv(SRC / "figure_r2_state_response_map.csv", index=False)

    profiles = ["safety_oriented", "balanced", "efficiency_oriented"]
    labels = ["Safety-oriented AV", "Balanced AV", "Efficiency-oriented AV"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharex=True, sharey=True)
    last_im = None
    for ax, profile, title in zip(axes, profiles, labels):
        d = grouped[grouped.av_profile == profile]
        pivot = d.pivot(index="margin_bin", columns="closing_bin", values="action_change_rate")
        counts = d.pivot(index="margin_bin", columns="closing_bin", values="scenario_n")
        arr = pivot.to_numpy(dtype=float) * 100.0
        last_im = ax.imshow(arr, origin="lower", aspect="auto", vmin=0, vmax=max(1.0, np.nanmax(grouped.action_change_rate * 100.0)))
        for iy in range(arr.shape[0]):
            for ix in range(arr.shape[1]):
                if np.isfinite(arr[iy, ix]):
                    n = int(counts.to_numpy()[iy, ix])
                    ax.text(ix, iy, f"{arr[iy, ix]:.1f}%\nn={n}", ha="center", va="center", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{iv.mid:.1f}" for iv in pivot.columns], rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{iv.mid:.1f}" for iv in pivot.index])
        ax.set_xlabel("Initial closing speed (m/s), bin midpoint")
    axes[0].set_ylabel("Initial safety margin (m), bin midpoint")
    if last_im is not None:
        cax = fig.add_axes([0.93, 0.19, 0.015, 0.61])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Share of nine HV states with BU-FB final-action change (%)")
    fig.suptitle("Where unilateral belief updating changes the final AV action")
    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.20, top=0.82, wspace=0.12)
    save(fig, "figure_r2_state_response_map")


def figure_r3_bu_learning_trajectories() -> None:
    d = read_csv(BASE_TABLES / "bu_belief_trajectories.csv")
    d = d[d.aggregation == "overall"].copy().sort_values("decision_epoch")
    d.to_csv(SRC / "figure_r3_bu_learning_trajectories.csv", index=False)
    x = d.decision_epoch.to_numpy()
    ticklabels = [f"{int(e)}\nn={int(n):,}" for e, n in zip(d.decision_epoch, d.number_at_risk)]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    ax = axes[0, 0]
    ax.plot(x, d.true_joint_probability_median, marker="o", label="True joint state")
    ax.fill_between(x, d.true_joint_probability_q25, d.true_joint_probability_q75, alpha=0.18)
    ax.set_ylabel("Posterior probability")
    ax.set_title("True joint-state posterior")
    ax.set_ylim(0, 1)

    ax = axes[0, 1]
    ax.plot(x, d.true_profile_probability_median, marker="o", label="True HV profile")
    ax.fill_between(x, d.true_profile_probability_q25, d.true_profile_probability_q75, alpha=0.16)
    ax.plot(x, d.true_delay_probability_median, marker="s", linestyle="--", label="True delay")
    ax.fill_between(x, d.true_delay_probability_q25, d.true_delay_probability_q75, alpha=0.12)
    ax.set_ylabel("Marginal posterior")
    ax.set_title("Marginal latent-state learning")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.plot(x, d.entropy_nats_median, marker="o")
    ax.fill_between(x, d.entropy_nats_q25, d.entropy_nats_q75, alpha=0.18)
    ax.set_ylabel("Entropy (nats)")
    ax.set_title("Belief entropy")

    ax = axes[1, 1]
    mask = d.prediction_error_rate.notna()
    ax.plot(x[mask], d.loc[mask, "prediction_error_rate"] * 100.0, marker="o")
    ax.set_ylabel("Prediction error (%)")
    ax.set_title("HV-response prediction error")
    ax.set_ylim(bottom=0)

    for ax in axes.ravel():
        ax.grid(alpha=0.2)
        ax.set_xticks(x)
        ax.set_xticklabels(ticklabels)
        ax.set_xlabel("Decision epoch and active runs")
    fig.suptitle("BU belief learning before merge initiation: median and interquartile range")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "figure_r3_bu_learning_trajectories")


def figure_r4_observation_noise() -> None:
    core = read_csv(SENS_TABLES / "core_conclusion_stability.csv")
    variant_sigma = {
        "observation_interval_mean_control": 0.00,
        "observation_noise_025": 0.25,
        "observation_noise_050": 0.50,
        "observation_noise_100": 1.00,
    }
    rows = []
    for v, sigma in variant_sigma.items():
        z = core[core.variant_id == v]
        if z.empty:
            raise ValueError(f"Missing registered observation variant in core table: {v}")
        for _, r in z.iterrows():
            vals = {
                "completion": r.BU_completion_rate,
                "prediction_error": r.BU_epoch_prediction_error_rate,
                "learning_joint_gain": r.BU_joint_probability_gain,
                "policy_change": r.BU_minus_FB_action_change_rate,
            }
            for metric, value in vals.items():
                rows.append({
                    "variant_id": v,
                    "sigma": sigma,
                    "seed": int(r.execution_seed),
                    "observation_likelihood_mode": "interval_mean",
                    "reference_role": "matched_zero_noise_control" if sigma == 0 else "positive_noise_case",
                    "metric": metric,
                    "value": float(value),
                })
    src = pd.DataFrame(rows)
    src.to_csv(SRC / "figure_r4_observation_noise.csv", index=False)
    src.groupby(["variant_id", "sigma", "metric"], as_index=False).agg(
        execution_count=("seed", "nunique"),
        median=("value", "median"),
        q25=("value", lambda x: x.quantile(0.25)),
        q75=("value", lambda x: x.quantile(0.75)),
        minimum=("value", "min"),
        maximum=("value", "max"),
    ).to_csv(SRC / "figure_r4_observation_noise_summary.csv", index=False)

    metrics = [
        ("completion", "BU completion (%)", 100.0),
        ("prediction_error", "BU prediction error (%)", 100.0),
        ("learning_joint_gain", "Mean true-state probability gain", 1.0),
        ("policy_change", "BU-FB final-action change (%)", 100.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (metric, title, scale) in zip(axes.ravel(), metrics):
        d = src[src.metric == metric].copy()
        for sigma in [0.0, 0.25, 0.5, 1.0]:
            vals = d[d.sigma == sigma].value.to_numpy() * scale
            if len(vals) == 0:
                continue
            offsets = np.linspace(-0.025, 0.025, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(np.full(len(vals), sigma) + offsets, vals, s=18, alpha=0.65)
            med = float(np.median(vals)); q1 = float(np.quantile(vals, 0.25)); q3 = float(np.quantile(vals, 0.75))
            ax.errorbar(sigma, med, yerr=[[med-q1], [q3-med]], fmt="o", capsize=3, linewidth=1.2)
        ax.set_title(title)
        ax.set_xlabel("Observation-noise SD, sigma (m/s²)")
        ax.grid(alpha=0.2)
    fig.suptitle("Interval-mean observation robustness relative to the matched zero-noise control")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "figure_r4_observation_noise")
    copy_figure_alias(
        "figure_r4_observation_noise",
        SENS_ROOT / "analysis" / "sensitivity" / "figures",
        "figure_s3_noise_median_iqr",
    )


def figure_r5_mismatch_effects() -> None:
    core = read_csv(SENS_TABLES / "core_conclusion_stability.csv")
    base_cond = read_csv(BASE_TABLES / "condition_summary.csv").set_index("information_condition")
    base_comp = float(base_cond.loc["BU", "merge_completed_rate"])
    base_mv = float(base_cond.loc["BU", "margin_violation_rate"])
    variants = [
        ("mismatch_attenuated", "Attenuated"),
        ("mismatch_amplified", "Amplified"),
        ("mismatch_adverse", "Adverse"),
        ("joint_noise050_mismatch_adverse", "Joint noise + adverse mismatch"),
    ]
    rows = []
    for vid, label in variants:
        z = core[core.variant_id == vid]
        reference_variant_id = "mismatch_adverse" if vid == "joint_noise050_mismatch_adverse" else "baseline"
        if reference_variant_id == "baseline":
            ref_comp, ref_mv = base_comp, base_mv
        else:
            ref = core[(core.variant_id == reference_variant_id) & (core.execution_seed == 0)]
            if len(ref) != 1:
                raise ValueError(f"Missing unique reference row: {reference_variant_id}")
            ref_comp = float(ref.iloc[0].BU_completion_rate)
            ref_mv = float(ref.iloc[0].BU_margin_violation_rate)
        for _, r in z.iterrows():
            rows.append({
                "variant_id": vid,
                "reference_variant_id": reference_variant_id,
                "label": label,
                "seed": int(r.execution_seed),
                "completion_delta_pp": (float(r.BU_completion_rate) - ref_comp) * 100.0,
                "margin_violation_delta_pp": (float(r.BU_margin_violation_rate) - ref_mv) * 100.0,
            })
    src = pd.DataFrame(rows)
    src.to_csv(SRC / "figure_r5_mismatch_effects.csv", index=False)
    src.groupby(["variant_id", "reference_variant_id", "label"], as_index=False).agg(
        execution_count=("seed", "nunique"),
        completion_delta_pp_median=("completion_delta_pp", "median"),
        completion_delta_pp_q25=("completion_delta_pp", lambda x: x.quantile(0.25)),
        completion_delta_pp_q75=("completion_delta_pp", lambda x: x.quantile(0.75)),
        margin_violation_delta_pp_median=("margin_violation_delta_pp", "median"),
        margin_violation_delta_pp_q25=("margin_violation_delta_pp", lambda x: x.quantile(0.25)),
        margin_violation_delta_pp_q75=("margin_violation_delta_pp", lambda x: x.quantile(0.75)),
    ).to_csv(SRC / "figure_r5_mismatch_effects_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    y = np.arange(len(variants))
    for ax, col, title in [
        (axes[0], "completion_delta_pp", "BU completion: matched-reference difference"),
        (axes[1], "margin_violation_delta_pp", "BU rear-margin violations: matched-reference difference"),
    ]:
        ax.axvline(0, linewidth=0.8)
        for i, (vid, label) in enumerate(variants):
            vals = src[src.variant_id == vid][col].to_numpy()
            if len(vals) > 1:
                jit = np.linspace(-0.12, 0.12, len(vals))
                ax.scatter(vals, np.full(len(vals), i) + jit, s=18, alpha=0.55)
                q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
                ax.hlines(i, q1, q3, linewidth=3)
                ax.plot(med, i, marker="o", markersize=5)
            else:
                ax.plot(vals[0], i, marker="o", markersize=5)
        ax.set_xlabel("Difference (percentage points)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_yticks(y)
        ax.set_yticklabels([v[1] for v in variants])
    fig.suptitle("Planner-execution mismatch robustness with matched references")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "figure_r5_mismatch_effects")


def figure_r6_waiting_interaction() -> None:
    w = read_csv(SENS_TABLES / "waiting_interaction_results.csv")
    d = w[(w.stratum_level == "av_profile") & (w.av_profile == "safety_oriented") & (w.information_condition == "BU")].copy()
    d = d.sort_values(["snoexp", "threshold"])
    d.to_csv(SRC / "figure_r6_waiting_interaction.csv", index=False)
    did_comp = ((d[(d.snoexp == 0.75) & (d.threshold == 0.99)].completion_rate.iloc[0] - d[(d.snoexp == 0.75) & (d.threshold == 0.90)].completion_rate.iloc[0]) -
                (d[(d.snoexp == 0.90) & (d.threshold == 0.99)].completion_rate.iloc[0] - d[(d.snoexp == 0.90) & (d.threshold == 0.90)].completion_rate.iloc[0])) * 100.0
    did_def = ((d[(d.snoexp == 0.75) & (d.threshold == 0.99)].deferral_rate.iloc[0] - d[(d.snoexp == 0.75) & (d.threshold == 0.90)].deferral_rate.iloc[0]) -
               (d[(d.snoexp == 0.90) & (d.threshold == 0.99)].deferral_rate.iloc[0] - d[(d.snoexp == 0.90) & (d.threshold == 0.90)].deferral_rate.iloc[0])) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for snoexp, g in d.groupby("snoexp"):
        axes[0].plot(g.threshold, g.completion_rate * 100.0, marker="o", label=f"Outside-exposure score = {snoexp:.2f}")
        axes[1].plot(g.threshold, g.deferral_rate * 100.0, marker="o", label=f"Outside-exposure score = {snoexp:.2f}")
    axes[0].set_title("Merge completion")
    axes[1].set_title("Final deferral")
    for ax in axes:
        ax.set_xlabel("Posterior safety threshold")
        ax.set_ylabel("Rate (%)")
        ax.set_xticks([0.90, 0.99])
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    axes[0].text(0.02, 0.94, f"Difference-in-differences: {did_comp:+.2f} pp", transform=axes[0].transAxes, fontsize=8, va="top")
    axes[1].text(0.02, 0.94, f"Difference-in-differences: {did_def:+.2f} pp", transform=axes[1].transAxes, fontsize=8, va="top")
    fig.suptitle("Waiting-dominance interaction for the safety-oriented BU policy")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "figure_r6_waiting_interaction")


def figure_r7_belief_learning_robustness() -> None:
    """Plot belief robustness on one preregistered reporting set only.

    The sensitivity analysis produces two legitimate belief-reporting sets:
    ``all_BU`` and ``update_opportunity``.  Figure R7 is a learning diagnostic,
    so it uses only ``update_opportunity``: BU runs that reached at least one
    pre-merge opportunity to revise the latent-state belief.  Rows from the two
    reporting sets must never be pooled as if they were repeated executions.
    """
    reporting_set = "update_opportunity"
    b = read_csv(SENS_TABLES / "belief_diagnostics_by_variant.csv")
    b = b[b["reporting_set"] == reporting_set].copy()
    if b.empty:
        raise ValueError(f"No belief diagnostics for reporting_set={reporting_set!r}")

    base_rows = b[(b.variant_id == "baseline") & (b.execution_seed == 0)]
    if len(base_rows) != 1:
        raise ValueError(
            "Figure R7 requires exactly one baseline row for the declared reporting set; "
            f"found {len(base_rows)}"
        )
    base = base_rows.iloc[0]
    baseline = {
        "true_state_probability_gain_median": float(base.true_state_probability_gain_median),
        "terminal_true_profile_posterior_median": float(base.terminal_true_profile_posterior_median),
        "terminal_true_delay_posterior_median": float(base.terminal_true_delay_posterior_median),
        "entropy_reduction_median": float(base.entropy_reduction_median),
        "numbers_at_risk": int(base.numbers_at_risk),
    }
    selected = [
        ("prior_uniform", "Uniform prior"),
        ("prior_optimistic", "Optimistic prior"),
        ("prior_pessimistic", "Pessimistic prior"),
        ("likelihood_025", "Likelihood SD 0.25"),
        ("likelihood_10", "Likelihood SD 1.00"),
        ("transition_4s", "Transition 4 s"),
        ("transition_8s", "Transition 8 s"),
        ("observation_noise_025", "Noise SD 0.25"),
        ("observation_noise_050", "Noise SD 0.50"),
        ("observation_noise_100", "Noise SD 1.00"),
        ("mismatch_adverse", "Adverse mismatch"),
        ("joint_noise050_mismatch_adverse", "Noise 0.50 + adverse mismatch"),
    ]
    metrics = [
        ("true_state_probability_gain_median", "True-state probability gain"),
        ("terminal_true_profile_posterior_median", "True-profile posterior"),
        ("terminal_true_delay_posterior_median", "True-delay posterior"),
        ("entropy_reduction_median", "Entropy reduction (nats)"),
    ]
    stochastic = {
        "observation_noise_025",
        "observation_noise_050",
        "observation_noise_100",
        "joint_noise050_mismatch_adverse",
    }
    rows = []
    for vid, label in selected:
        z = b[b.variant_id == vid].copy()
        if z.empty:
            continue
        expected = 10 if vid in stochastic else 1
        if z.execution_seed.nunique() != expected or len(z) != expected:
            raise ValueError(
                f"Figure R7 expected {expected} execution(s) for {vid} on "
                f"{reporting_set}, found rows={len(z)}, seeds={z.execution_seed.nunique()}"
            )
        for metric, metric_label in metrics:
            vals = z[metric].astype(float).to_numpy() - baseline[metric]
            rows.append({
                "variant_id": vid,
                "label": label,
                "reporting_set": reporting_set,
                "metric": metric,
                "metric_label": metric_label,
                "n_executions": int(z.execution_seed.nunique()),
                "median_delta": float(np.median(vals)),
                "q25_delta": float(np.quantile(vals, 0.25)),
                "q75_delta": float(np.quantile(vals, 0.75)),
                "min_delta": float(vals.min()),
                "max_delta": float(vals.max()),
                "numbers_at_risk_median": float(z.numbers_at_risk.median()),
            })
    src = pd.DataFrame(rows)
    if set(src["reporting_set"].unique()) != {reporting_set}:
        raise AssertionError("Figure R7 source data mixed reporting sets")
    src.to_csv(SRC / "figure_r7_belief_learning_robustness.csv", index=False)

    labels = [x[1] for x in selected if x[0] in src.variant_id.unique()]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 6.2), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        d = src[src.metric == metric].set_index("label").loc[labels].reset_index()
        ax.axvline(0, linewidth=0.8)
        for i, r in d.iterrows():
            ax.hlines(i, r.min_delta, r.max_delta, linewidth=0.8)
            ax.hlines(i, r.q25_delta, r.q75_delta, linewidth=3)
            ax.plot(r.median_delta, i, marker="o", markersize=4)
        ax.set_title(title)
        ax.set_xlabel("Difference from baseline")
        ax.grid(axis="x", alpha=0.2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
    fig.suptitle("Belief-learning robustness: update-opportunity reporting set")
    fig.text(
        0.5,
        0.01,
        "Only BU runs with at least one pre-merge update opportunity are included. "
        "For stochastic variants, thin lines show the ten-seed range and thick lines the IQR; "
        "deterministic variants are single executions.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "figure_r7_belief_learning_robustness")

def _pick_convergence(df: pd.DataFrame, comparison: str, statistic_type: str, info: str, metric: str) -> float:
    z = df[(df.comparison == comparison) & (df.statistic_type == statistic_type) & (df.information_condition_or_contrast == info) & (df.metric == metric)]
    if z.empty:
        raise KeyError((comparison, statistic_type, info, metric))
    return float(z.iloc[0].absolute_difference)


def figure_r8_design_robustness() -> None:
    conv = read_csv(SENS_TABLES / "numerical_and_bank_convergence.csv")
    core = read_csv(SENS_TABLES / "core_conclusion_stability.csv")
    base_pairs = read_csv(BASE_TABLES / "matched_contrasts.csv")
    base_bu_fb = float(base_pairs[(base_pairs.contrast_id == "BU_minus_FB") & (base_pairs.metric == "merge_completed")].iloc[0].mean_difference * 100.0)
    base_cond = read_csv(BASE_TABLES / "condition_summary.csv").set_index("information_condition")
    base_bu = float(base_cond.loc["BU", "merge_completed_rate"])

    rows = []
    rows.append({"check": "Integration dt 0.05 s", "completion_delta_pp": _pick_convergence(conv, "integration_dt_0.10_vs_0.05", "outcome_rate", "BU", "merge_completed") * 100.0,
                 "bu_fb_contrast_delta_pp": _pick_convergence(conv, "integration_dt_0.10_vs_0.05", "matched_contrast_pp", "BU_minus_FB", "merge_completed")})
    rows.append({"check": "Bank 250 exact subset", "completion_delta_pp": _pick_convergence(conv, "bank_250_vs_shared_baseline250", "outcome_rate", "BU", "merge_completed") * 100.0,
                 "bu_fb_contrast_delta_pp": _pick_convergence(conv, "bank_250_vs_shared_baseline250", "matched_contrast_pp", "BU_minus_FB", "merge_completed")})
    rows.append({"check": "Bank 1000 full", "completion_delta_pp": _pick_convergence(conv, "bank_1000_full1000_vs_baseline500", "outcome_rate", "BU", "merge_completed") * 100.0,
                 "bu_fb_contrast_delta_pp": _pick_convergence(conv, "bank_1000_full1000_vs_baseline500", "matched_contrast_pp", "BU_minus_FB", "merge_completed")})
    for vid, label in [("scenario_narrow", "Narrow scenario range"), ("scenario_challenging", "Challenging scenario range")]:
        r = core[core.variant_id == vid].iloc[0]
        rows.append({"check": label, "completion_delta_pp": (float(r.BU_completion_rate) - base_bu) * 100.0,
                     "bu_fb_contrast_delta_pp": float(r.BU_minus_FB_completion_pp) - base_bu_fb})
    src = pd.DataFrame(rows)
    src.to_csv(SRC / "figure_r8_design_robustness.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    y = np.arange(len(src))
    for ax, col, title in [
        (axes[0], "completion_delta_pp", "BU completion"),
        (axes[1], "bu_fb_contrast_delta_pp", "BU-FB completion contrast"),
    ]:
        ax.axvline(0, linewidth=0.8)
        ax.scatter(src[col], y, s=30)
        for i, v in enumerate(src[col]):
            ax.plot([0, v], [i, i], linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Difference from baseline (percentage points)")
        ax.grid(axis="x", alpha=0.2)
        ax.set_yticks(y)
        ax.set_yticklabels(src.check)
    fig.suptitle("Numerical and scenario-design robustness")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "figure_r8_design_robustness")


def _filter_csv_chunks(path: Path, run_ids: set[str], usecols: list[str] | None = None, compression: str | None = None, chunksize: int = 200_000) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, compression=compression, chunksize=chunksize):
        z = chunk[chunk.run_id.isin(run_ids)]
        if not z.empty:
            parts.append(z)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols or [])


def figure_r9_matched_case() -> None:
    cases = read_csv(BASE_TABLES / "matched_case_examples.csv")
    case = cases[cases.case_id == "CASE02"].copy()
    run_ids = set(case.run_id.astype(str))
    traj_path = BASE_DATA / "trajectories.csv.gz"
    decisions_path = BASE_DATA / "decisions.csv"
    beliefs_path = BASE_DATA / "beliefs.csv"
    if traj_path.exists() and decisions_path.exists() and beliefs_path.exists():
        tr = _filter_csv_chunks(traj_path, run_ids, compression="gzip")
        dec = _filter_csv_chunks(decisions_path, run_ids)
        bel = _filter_csv_chunks(beliefs_path, run_ids)
        tr.to_csv(SRC / "figure_r9_case02_trajectories.csv", index=False)
        dec.to_csv(SRC / "figure_r9_case02_decisions.csv", index=False)
        bel.to_csv(SRC / "figure_r9_case02_beliefs.csv", index=False)
    else:
        # Compact executable releases retain the validated case-specific extracts
        # so publication figures remain reproducible before the full baseline is rerun.
        tr = read_csv(SRC / "figure_r9_case02_trajectories.csv")
        dec = read_csv(SRC / "figure_r9_case02_decisions.csv")
        bel = read_csv(SRC / "figure_r9_case02_beliefs.csv")

    cond_by_run = case.set_index("run_id").condition.to_dict()
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 8.2), sharex=False)
    for rid, g in tr.groupby("run_id"):
        label = cond_by_run.get(rid, rid)
        axes[0].plot(g.time_s, g.safety_margin_m, label=label)
        axes[1].plot(g.time_s, g.a_a_effective_mps2, label=f"AV {label}")
        axes[1].plot(g.time_s, g.a_h_effective_mps2, linestyle="--", label=f"HV {label}")
    axes[0].axhline(0, linewidth=0.9)
    axes[0].set_ylabel("Safety margin (m)")
    axes[0].set_title("Physical safety margin")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    for rid, g in dec.groupby("run_id"):
        label = cond_by_run.get(rid, rid)
        for _, r in g.iterrows():
            axes[0].axvline(r.decision_time_s, linewidth=0.35, alpha=0.15)
        final = g.sort_values("decision_epoch").iloc[-1]
        axes[0].text(0.99, 0.93 if label == "FB" else 0.83, f"{label}: final {final.selected_av_action}, trigger={final.selected_trigger_time_s:.1f}s", transform=axes[0].transAxes, ha="right", fontsize=8)
    axes[1].set_ylabel("Effective acceleration (m/s²)")
    axes[1].set_title("Executed longitudinal control")
    axes[1].legend(frameon=False, ncol=2)
    axes[1].grid(alpha=0.2)

    # True-state posterior by epoch. FB is frozen; BU updates.
    for rid, g in bel.groupby("run_id"):
        label = cond_by_run.get(rid, rid)
        t = g[g.true_state == 1].sort_values("decision_epoch")
        axes[2].plot(t.decision_epoch, t.posterior_probability, marker="o", label=label)
    axes[2].set_ylabel("True-state posterior")
    axes[2].set_xlabel("Decision epoch")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Belief state")
    axes[2].legend(frameon=False)
    axes[2].grid(alpha=0.2)
    fig.suptitle("Representative matched case: BU avoids an FB rear-margin violation")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "figure_r9_matched_case")


def build_inventory() -> None:
    descriptions = [
        ("R1", "figure_r1_primary_matched_effects", "Primary matched effects with designed-scenario heterogeneity", "Baseline matched_primary_pairs.csv"),
        ("R2", "figure_r2_state_response_map", "Initial-state map of BU-FB final-action changes", "Baseline game_instances.csv + scenarios.csv"),
        ("R3", "figure_r3_bu_learning_trajectories", "BU learning trajectories with median, IQR and numbers at risk", "Baseline bu_belief_trajectories.csv"),
        ("R4", "figure_r4_observation_noise", "Interval-mean observation-noise seed distribution and median/IQR relative to a matched zero-noise control", "core_conclusion_stability.csv"),
        ("R5", "figure_r5_mismatch_effects", "Planner-execution mismatch effects using baseline or matched adverse-mismatch references", "core_conclusion_stability.csv"),
        ("R6", "figure_r6_waiting_interaction", "Waiting-dominance interaction and difference-in-differences", "waiting_interaction_results.csv"),
        ("R7", "figure_r7_belief_learning_robustness", "Baseline-relative belief-learning robustness", "belief_diagnostics_by_variant.csv + baseline learning table"),
        ("R8", "figure_r8_design_robustness", "Numerical and scenario-design robustness", "numerical_and_bank_convergence.csv + core_conclusion_stability.csv"),
        ("R9", "figure_r9_matched_case", "Representative matched trajectory and belief trace", "Baseline trajectories/decisions/beliefs for CASE02"),
    ]
    pd.DataFrame(descriptions, columns=["figure_id", "stem", "description", "primary_source"]).to_csv(OUT / "publication_figure_inventory.csv", index=False)


def main() -> None:
    figure_r1_primary_matched_effects()
    figure_r2_state_response_map()
    figure_r3_bu_learning_trajectories()
    figure_r4_observation_noise()
    figure_r5_mismatch_effects()
    figure_r6_waiting_interaction()
    figure_r7_belief_learning_robustness()
    figure_r8_design_robustness()
    figure_r9_matched_case()
    build_inventory()
    print(f"Wrote publication figures to {OUT}")


if __name__ == "__main__":
    main()
