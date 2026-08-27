#!/usr/bin/env python3
"""Build machine-readable source data for the manuscript Results section.

This script does not rerun the simulator. It derives the exact values used in
Tables 4-7, Figure 4, and the baseline transition claims from the frozen
baseline and approved sensitivity analysis tables that were already validated.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

SCRIPT = Path(__file__).resolve()
RELEASE_ROOT = SCRIPT.parents[2]
BASE_ROOT = RELEASE_ROOT / "baseline_frozen" / "AV_HV_baseline_database_v1"
TABLES = BASE_ROOT / "analysis" / "tables"
SENS_TABLES = RELEASE_ROOT / "sensitivity_extension" / "analysis" / "sensitivity" / "tables"
GAMES = BASE_ROOT / "data" / "baseline" / "game_instances.csv"
OUT = RELEASE_ROOT / "sensitivity_extension" / "analysis" / "manuscript_results" / "source_data"
OUT.mkdir(parents=True, exist_ok=True)


def read(name: str) -> pd.DataFrame:
    path = TABLES / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def build_table4() -> None:
    d = read("condition_summary.csv").set_index("information_condition")
    order = ["CI", "OL", "FB", "BU"]
    rows = []
    for c in order:
        r = d.loc[c]
        rows.append({
            "information_condition": c,
            "run_count": int(r.run_count),
            "completion_pct": float(r.merge_completed_rate * 100),
            "final_deferral_pct": float(r.final_deferral_rate * 100),
            "rear_margin_violation_pct": float(r.margin_violation_rate * 100),
            "any_run_prediction_error_pct": float(r.prediction_error_any_rate * 100),
            "median_min_margin_m": float(r.min_margin_m_median),
            "median_min_ttc_s": float(r.min_ttc_s_median),
            "mean_av_control_effort_m2_s3": float(r.av_control_effort_m2_s3_mean),
            "min_margin_eligible_n": int(r.min_margin_m_denominator),
            "min_ttc_eligible_n": int(r.min_ttc_s_denominator),
        })
    pd.DataFrame(rows).to_csv(OUT / "table_4_baseline_outcomes.csv", index=False)


def build_table5() -> None:
    d = read("stratified_outcome_summary.csv")
    d = d[d.information_condition == "CI"].copy()
    d["completion_pct"] = d.merge_completed_rate * 100
    rows = []
    profiles = ["safety_oriented", "balanced", "efficiency_oriented"]
    hv_profiles = ["cautious", "moderate", "aggressive"]
    delays = [0.75, 1.25, 1.50]
    for av in profiles:
        for hv in hv_profiles:
            z = d[(d.av_profile == av) & (d.true_hv_profile == hv)]
            row = {"av_profile": av, "true_hv_profile": hv}
            for delay in delays:
                q = z[z.true_delay_nominal_s.round(2) == round(delay, 2)]
                if len(q) != 1:
                    raise ValueError((av, hv, delay, len(q)))
                row[f"completion_pct_delay_{delay:.2f}"] = float(q.iloc[0].completion_pct)
                row[f"run_count_delay_{delay:.2f}"] = int(q.iloc[0].run_count)
            row["completion_pct_mean_across_delays"] = float(z.completion_pct.mean())
            row["total_run_count"] = int(z.run_count.sum())
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "table_5_ci_heterogeneity.csv", index=False)


def build_figure4() -> None:
    d = read("action_distribution.csv").copy()
    order = pd.CategoricalDtype(["CI", "OL", "FB", "BU"], ordered=True)
    d["information_condition"] = d.information_condition.astype(order)
    d = d.sort_values(["information_condition", "av_profile", "final_av_action"])
    d.to_csv(OUT / "figure_4_action_distribution.csv", index=False)


def build_transitions() -> None:
    a = read("final_action_transitions.csv")
    a = a[a.aggregation == "overall"].copy()
    a["claim_type"] = "final_action_transition"
    a.to_csv(OUT / "baseline_final_action_transitions.csv", index=False)

    m = read("matched_contrasts.csv")
    keep_metrics = ["merge_completed", "final_deferral", "margin_violation", "prediction_error_any"]
    m = m[m.metric.isin(keep_metrics)].copy()
    m["claim_type"] = "matched_binary_outcome_transition"
    m.to_csv(OUT / "baseline_binary_transition_claims.csv", index=False)


def build_table6() -> None:
    matched = read("matched_contrasts.csv")
    actions = read("final_action_transitions.csv")
    order = [
        ("FB_minus_OL", "FB - OL"),
        ("BU_minus_FB", "BU - FB"),
        ("CI_minus_BU", "CI - BU"),
    ]
    rows = []
    for contrast_id, label in order:
        metric_rows = {
            output: matched[(matched.contrast_id == contrast_id) & (matched.metric == metric)]
            for output, metric in {
                "completion_pp": "merge_completed",
                "final_deferral_pp": "final_deferral",
                "rear_margin_violation_pp": "margin_violation",
                "prediction_error_pp": "prediction_error_any",
            }.items()
        }
        action = actions[(actions.contrast_id == contrast_id) & (actions.aggregation == "overall")]
        if any(len(frame) != 1 for frame in metric_rows.values()) or action.empty:
            raise ValueError(f"Incomplete Table 6 source for {contrast_id}")
        completion = metric_rows["completion_pp"].iloc[0]
        rows.append({
            "contrast_id": contrast_id,
            "contrast": label,
            "matched_run_pairs_n": int(completion.pair_count),
            "completion_pp": float(completion.mean_difference) * 100.0,
            "final_deferral_pp": float(metric_rows["final_deferral_pp"].iloc[0].mean_difference) * 100.0,
            "rear_margin_violation_pp": float(metric_rows["rear_margin_violation_pp"].iloc[0].mean_difference) * 100.0,
            "final_action_changes_n": int(action.loc[action.changed == 1, "count"].sum()),
            "final_action_change_pct": float(action.loc[action.changed == 1, "count"].sum()) / float(action.iloc[0].denominator) * 100.0,
            "prediction_error_pp": float(metric_rows["prediction_error_pp"].iloc[0].mean_difference) * 100.0,
        })
    pd.DataFrame(rows).to_csv(OUT / "table_6_matched_contrasts.csv", index=False)


def build_table7() -> None:
    core = pd.read_csv(SENS_TABLES / "core_conclusion_stability.csv")
    selected = [
        ("baseline", "Baseline"),
        ("num_dt_005", "Integration dt = 0.05 s"),
        ("bank_250_coverage", "Bank 250"),
        ("bank_1000_augmented", "Bank 1000"),
        ("scenario_narrow", "Narrow scenario range"),
        ("scenario_challenging", "Challenging scenario range"),
        ("noexposure_75", "Outside-exposure score = 0.75"),
        ("av_safety_weight_50", "AV safety weight = 0.50"),
        ("mismatch_amplified", "Amplified execution mismatch"),
    ]
    rows = []
    for variant_id, label in selected:
        z = core[(core.variant_id == variant_id) & (core.execution_seed == 0)]
        if len(z) != 1:
            raise ValueError(f"Table 7 requires one deterministic row for {variant_id}; found {len(z)}")
        r = z.iloc[0]
        rows.append({
            "variant_id": variant_id,
            "variant_label": label,
            "bu_completion_pct": float(r.BU_completion_rate) * 100.0,
            "bu_rear_margin_violation_pct": float(r.BU_margin_violation_rate) * 100.0,
            "bu_minus_fb_completion_pp": float(r.BU_minus_FB_completion_pp),
            "bu_minus_fb_action_change_pct": float(r.BU_minus_FB_action_change_rate) * 100.0,
        })
    pd.DataFrame(rows).to_csv(OUT / "table_7_selected_sensitivity.csv", index=False)



def build_rq1_ci_outcome_coverage() -> None:
    games = pd.read_csv(GAMES)
    ci = games[games.information_condition == "CI"].copy()
    rows = []
    for factor, column in [("av_profile", "av_profile"), ("true_hv_profile", "true_hv_profile"), ("true_delay_nominal_s", "true_delay_nominal_s")]:
        for level, z in ci.groupby(column, dropna=False):
            completed = z[z.merge_completed == 1]
            exposed = z[z.min_margin_m.notna()]
            ttc = z[z.min_ttc_s.notna()]
            rows.append({
                "factor": factor,
                "level": level,
                "run_count": len(z),
                "completion_pct": z.merge_completed.mean() * 100.0,
                "rear_margin_violation_pct": z.margin_violation.mean() * 100.0,
                "critical_ttc_pct": z.critical_ttc.mean() * 100.0,
                "model_defined_conflict_pct": z.conflict.mean() * 100.0,
                "completed_n": len(completed),
                "median_completion_time_s": completed.completion_time_s.median() if len(completed) else float("nan"),
                "rear_gap_exposure_n": len(exposed),
                "median_min_margin_m_exposed": exposed.min_margin_m.median() if len(exposed) else float("nan"),
                "ttc_eligible_n": len(ttc),
                "median_min_ttc_s_eligible": ttc.min_ttc_s.median() if len(ttc) else float("nan"),
                "mean_av_control_effort_m2_s3": z.av_control_effort_m2_s3.mean(),
            })
    pd.DataFrame(rows).to_csv(OUT / "rq1_ci_outcome_coverage.csv", index=False)


def build_rq2_prediction_error_exposure() -> None:
    games = pd.read_csv(GAMES)
    rows = []
    for condition in ["OL", "FB"]:
        z = games[games.information_condition == condition]
        rows.append({
            "information_condition": condition,
            "run_count": len(z),
            "any_run_prediction_error_pct": z.prediction_error_any.mean() * 100.0,
            "decision_count_mean": z.decision_count.mean(),
            "decision_count_median": z.decision_count.median(),
            "decision_count_q25": z.decision_count.quantile(0.25),
            "decision_count_q75": z.decision_count.quantile(0.75),
            "decision_count_min": z.decision_count.min(),
            "decision_count_max": z.decision_count.max(),
        })
    frame = pd.DataFrame(rows)
    diff = float(frame.loc[frame.information_condition == "FB", "any_run_prediction_error_pct"].iloc[0] - frame.loc[frame.information_condition == "OL", "any_run_prediction_error_pct"].iloc[0])
    frame["fb_minus_ol_any_run_prediction_error_pp"] = diff
    frame.to_csv(OUT / "rq2_prediction_error_exposure.csv", index=False)

def build_index() -> None:
    rows = [
        {
            "manuscript_item": "Table 4. Baseline outcome summary",
            "machine_readable_source": "analysis/manuscript_results/source_data/table_4_baseline_outcomes.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/condition_summary.csv",
            "notes": "Includes the mean AV control-effort value used in the manuscript and eligible denominators for margin/TTC summaries.",
        },
        {
            "manuscript_item": "Table 5. Complete-information heterogeneity",
            "machine_readable_source": "analysis/manuscript_results/source_data/table_5_ci_heterogeneity.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/stratified_outcome_summary.csv",
            "notes": "CI completion by AV profile, true HV profile and true delay, with 500 runs in each profile-delay cell.",
        },
        {
            "manuscript_item": "Figure 4. Final-action distribution",
            "machine_readable_source": "analysis/manuscript_results/source_data/figure_4_action_distribution.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/action_distribution.csv",
            "notes": "Counts, denominators and proportions for A1/A2/A3 by information condition and AV profile.",
        },
        {
            "manuscript_item": "Section 5.3/5.4 final-action transition claims",
            "machine_readable_source": "analysis/manuscript_results/source_data/baseline_final_action_transitions.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/final_action_transitions.csv",
            "notes": "Direction-specific A1/A2/A3 transitions for FB-OL, BU-FB and CI-BU.",
        },
        {
            "manuscript_item": "Section 5.3/5.4 completion, deferral and safety transition claims",
            "machine_readable_source": "analysis/manuscript_results/source_data/baseline_binary_transition_claims.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/matched_contrasts.csv",
            "notes": "Improvement, deterioration and tie counts for matched binary outcomes.",
        },
        {
            "manuscript_item": "Section 5.2 RQ1 outcome coverage",
            "machine_readable_source": "analysis/manuscript_results/source_data/rq1_ci_outcome_coverage.csv",
            "upstream_validated_source": "baseline_frozen/.../data/baseline/game_instances.csv",
            "notes": "CI decision, safety, efficiency and AV-effort summaries by AV profile, true HV profile and delay; conditional denominators are retained.",
        },
        {
            "manuscript_item": "Section 5.3 RQ2 prediction-error exposure",
            "machine_readable_source": "analysis/manuscript_results/source_data/rq2_prediction_error_exposure.csv",
            "upstream_validated_source": "baseline_frozen/.../data/baseline/game_instances.csv",
            "notes": "OL/FB any-run prediction-error incidence with decision-count exposure, supporting the distinction between cumulative run-level error and per-opportunity accuracy.",
        },
        {
            "manuscript_item": "Table 6. Matched contrasts",
            "machine_readable_source": "analysis/manuscript_results/source_data/table_6_matched_contrasts.csv",
            "upstream_validated_source": "baseline_frozen/.../analysis/tables/matched_contrasts.csv + final_action_transitions.csv",
            "notes": "Exact completion, final-deferral, rear-margin-violation, final-action-change and prediction-error values for the three declared matched contrasts.",
        },
        {
            "manuscript_item": "Table 7. Selected sensitivity results",
            "machine_readable_source": "analysis/manuscript_results/source_data/table_7_selected_sensitivity.csv",
            "upstream_validated_source": "sensitivity_extension/analysis/sensitivity/tables/core_conclusion_stability.csv",
            "notes": "Exact nine rows and display order used in the manuscript table.",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "manuscript_results_source_index.csv", index=False)


def main() -> None:
    build_table4()
    build_table5()
    build_figure4()
    build_transitions()
    build_table6()
    build_table7()
    build_rq1_ci_outcome_coverage()
    build_rq2_prediction_error_exposure()
    build_index()
    print(f"Wrote manuscript Results source data to {OUT}")


if __name__ == "__main__":
    main()
