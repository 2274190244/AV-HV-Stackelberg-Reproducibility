#!/usr/bin/env python3
"""Build sensitivity analysis tables and required S1-S6 figures.

S7 is an optional numerical/scenario-design robustness figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.sensitivity import load_registry
from av_hv_sim.sensitivity_analysis import analyse_all


def savefig(fig, name, out):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _require_variants(frame, variant_ids, label):
    missing = sorted(set(variant_ids) - set(frame.variant_id.astype(str)))
    if missing:
        raise ValueError(f"{label} missing required variants: {missing}")


def _median_iqr(frame, metric):
    return frame.groupby("variant_id")[metric].agg(
        median="median", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)
    )


def _errorbars(axis, summary, ylabel):
    y = np.arange(len(summary))
    axis.errorbar(
        summary["median"], y,
        xerr=np.vstack((summary["median"] - summary["q1"], summary["q3"] - summary["median"])),
        fmt="o", capsize=3,
    )
    axis.set_yticks(y, summary.index)
    axis.set_xlabel(ylabel)
    axis.axvline(0, color="gray", linestyle="--", linewidth=0.8)


def main():
    out = ROOT / "analysis" / "sensitivity"
    tables, figs, summaries = out / "tables", out / "figures", out / "summaries"
    for directory in (tables, figs, summaries):
        directory.mkdir(parents=True, exist_ok=True)
    # Prevent figures from an older semantic mapping being mixed into corrected v2.
    for old_figure in figs.glob("figure_s*.png"):
        old_figure.unlink()
    for old_figure in figs.glob("figure_s*.pdf"):
        old_figure.unlink()

    frames = analyse_all(ROOT)
    names = {
        "condition": "execution_condition_summary",
        "matched": "execution_matched_contrasts",
        "prediction": "execution_prediction_summary",
        "learning": "execution_learning_summary",
        "condition_stability": "condition_seed_stability",
        "matched_stability": "matched_seed_stability",
        "learning_stability": "learning_seed_stability",
        "prediction_stability": "prediction_seed_stability",
        "core": "core_conclusion_stability",
    }
    for key, name in names.items():
        frames[key].to_csv(tables / f"{name}.csv", index=False)

    registry = load_registry(ROOT / "config/sensitivity/sensitivity_registry.json")
    pd.DataFrame([
        {
            "variant_id": variant["variant_id"],
            "group": variant["group"],
            "purpose": variant["purpose"],
            "execution_count": len(variant["execution_seeds"]),
            "observation_noise_std_mps2": variant["observation_noise_std_mps2"],
        }
        for variant in registry["variants"]
    ]).to_csv(tables / "variant_registry_summary.csv", index=False)

    core = frames["core"]
    deterministic = core[
        ~core.variant_id.str.startswith(("observation_noise", "joint_noise"))
        & (core.variant_id != "baseline")
    ].copy()

    # S1: completion and final deferral are co-primary outcome summaries.
    d = deterministic.groupby("variant_id").median(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, len(d) * 0.24)))
    y = np.arange(len(d))
    axes[0].scatter(d.BU_completion_rate * 100, y)
    axes[1].scatter(d.safety_oriented_deferral_rate * 100, y)
    for axis in axes:
        axis.set_yticks(y, d.index)
    axes[0].set_xlabel("BU completion rate (%)")
    axes[1].set_xlabel("Safety-oriented final deferral rate (%)")
    axes[0].set_title("Completion")
    axes[1].set_title("Deferral")
    fig.suptitle("S1. Deterministic completion and deferral sensitivity")
    savefig(fig, "figure_s1_completion_deferral", figs)

    # S2: all three pre-specified matched completion contrasts.
    contrast_metrics = [
        ("FB_minus_OL_completion_pp", "FB–OL"),
        ("BU_minus_FB_completion_pp", "BU–FB"),
        ("CI_minus_BU_completion_pp", "CI–BU"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, max(6, len(d) * 0.24)), sharey=True)
    for axis, (metric, title) in zip(axes, contrast_metrics, strict=True):
        axis.scatter(d[metric], y)
        axis.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        axis.set_yticks(y, d.index)
        axis.set_xlabel("Matched completion difference (pp)")
        axis.set_title(title)
    fig.suptitle("S2. Three primary matched contrasts")
    savefig(fig, "figure_s2_three_matched_contrasts", figs)

    # Canonical S3 is the byte-identical alias of reader-facing Figure R4. It
    # is built by build_aap_reader_figures.py from the matched zero-noise
    # interval-mean control and the three positive-noise variants. Remove any
    # legacy positive-noise-only S3 so a partial run cannot leave it behind.
    for suffix in (".png", ".pdf"):
        (figs / f"figure_s3_noise_median_iqr{suffix}").unlink(missing_ok=True)

    # S4: three pure mismatches plus the joint adverse mismatch/noise stress test.
    mismatch_ids = [
        "mismatch_attenuated", "mismatch_amplified", "mismatch_adverse",
        "joint_noise050_mismatch_adverse",
    ]
    _require_variants(core, mismatch_ids, "S4")
    mismatch = core[core.variant_id.isin(mismatch_ids)].groupby("variant_id").median(numeric_only=True).reindex(mismatch_ids)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(mismatch))
    axes[0].bar(x, mismatch.BU_completion_rate * 100)
    axes[1].bar(x, mismatch.BU_margin_violation_rate * 100)
    for axis in axes:
        axis.set_xticks(x, mismatch.index, rotation=25, ha="right")
    axes[0].set_ylabel("BU completion rate (%)")
    axes[1].set_ylabel("BU margin-violation rate (%)")
    axes[0].set_title("Completion")
    axes[1].set_title("Margin violation")
    fig.suptitle("S4. Four model-mismatch stress tests")
    savefig(fig, "figure_s4_four_mismatch_tests", figs)

    # S5: complete 2x2 waiting interaction.
    waiting_ids = [
        "joint_wait_75_threshold_90", "joint_wait_75_threshold_99",
        "joint_wait_90_threshold_90", "joint_wait_90_threshold_99",
    ]
    _require_variants(core, waiting_ids, "S5")
    joint = core[core.variant_id.isin(waiting_ids)].groupby("variant_id").median(numeric_only=True)
    matrix = np.array([
        [joint.loc["joint_wait_75_threshold_90", "safety_oriented_deferral_rate"],
         joint.loc["joint_wait_75_threshold_99", "safety_oriented_deferral_rate"]],
        [joint.loc["joint_wait_90_threshold_90", "safety_oriented_deferral_rate"],
         joint.loc["joint_wait_90_threshold_99", "safety_oriented_deferral_rate"]],
    ])
    fig, axis = plt.subplots(figsize=(6, 4))
    image = axis.imshow(matrix, aspect="auto")
    axis.set_xticks([0, 1], ["0.90", "0.99"])
    axis.set_yticks([0, 1], ["0.75", "0.90"])
    axis.set_xlabel("Posterior safety threshold")
    axis.set_ylabel("Outside-exposure score")
    axis.set_title("S5. Waiting-policy 2x2 final deferral")
    for i in range(2):
        for j in range(2):
            axis.text(j, i, f"{matrix[i, j] * 100:.1f}%", ha="center", va="center")
    fig.colorbar(image, ax=axis)
    savefig(fig, "figure_s5_waiting_2x2", figs)

    # S6: belief learning includes joint/profile/delay, entropy and n-at-risk.
    learning = frames["learning"]
    learning = learning[learning.reporting_set == "update_opportunity"].copy()
    belief_ids = [variant["variant_id"] for variant in registry["variants"] if variant["group"] == "belief"]
    _require_variants(learning, belief_ids, "S6")
    belief = learning[learning.variant_id.isin(belief_ids)].groupby("variant_id").median(numeric_only=True).reindex(belief_ids)
    s6_metrics = [
        ("joint_probability_gain_mean", "Joint gain"),
        ("terminal_true_profile_probability_mean", "True-profile posterior"),
        ("terminal_true_delay_probability_mean", "True-delay posterior"),
        ("entropy_reduction_nats_mean", "Entropy reduction (nats)"),
        ("numbers_at_risk", "Update opportunities (n-at-risk)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for axis, (metric, title) in zip(axes.ravel(), s6_metrics, strict=False):
        axis.bar(np.arange(len(belief)), belief[metric])
        axis.set_xticks(np.arange(len(belief)), belief.index, rotation=30, ha="right")
        axis.set_title(title)
    axes.ravel()[-1].axis("off")
    fig.suptitle("S6. Belief learning diagnostics")
    savefig(fig, "figure_s6_belief_learning", figs)

    # Optional S7: numerical and scenario-design robustness.
    design_ids = ["num_dt_005", "bank_250_coverage", "bank_1000_augmented", "scenario_narrow", "scenario_challenging"]
    _require_variants(core, design_ids, "optional S7")
    design = core[core.variant_id.isin(design_ids)].groupby("variant_id").median(numeric_only=True).reindex(design_ids)
    baseline = core[core.variant_id == "baseline"].iloc[0]
    labels = ["baseline", *design_ids]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(x, [baseline.BU_completion_rate * 100, *(design.BU_completion_rate * 100)])
    axes[1].bar(x, [baseline.BU_margin_violation_rate * 100, *(design.BU_margin_violation_rate * 100)])
    for axis in axes:
        axis.set_xticks(x, labels, rotation=30, ha="right")
    axes[0].set_ylabel("BU completion rate (%)")
    axes[1].set_ylabel("BU margin-violation rate (%)")
    axes[0].set_title("Completion")
    axes[1].set_title("Margin violation")
    fig.suptitle("Optional S7. Numerical and scenario-design robustness")
    savefig(fig, "figure_s7_optional_design_robustness", figs)

    baseline_record = core[core.variant_id == "baseline"].iloc[0].to_dict()
    summary = {
        "baseline": baseline_record,
        "variant_executions": int(len(core) - 1),
        "required_figures": [f"S{i}" for i in range(1, 7)],
        "optional_figures": ["S7"],
        "figure_files": sorted(path.name for path in figs.glob("*")),
        "table_files": sorted(path.name for path in tables.glob("*.csv")),
    }
    (summaries / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (summaries / "sensitivity_results_summary.md").write_text(
        "# Sensitivity and Robustness Results Summary\n\n"
        f"Completed variant executions: {len(core) - 1}.\n\n"
        "Required figures S1, S2 and S4-S6 are built here; canonical S3 is the Figure R4 alias built by build_aap_reader_figures.py. Design robustness is optional S7.\n"
    )
    print(out)


if __name__ == "__main__":
    main()
