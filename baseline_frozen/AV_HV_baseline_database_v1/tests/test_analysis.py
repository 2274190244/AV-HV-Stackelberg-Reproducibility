from __future__ import annotations

import pandas as pd
import pytest

from av_hv_sim.analysis import (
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


def _games() -> pd.DataFrame:
    rows = []
    for scenario, av_profile, true_state in (
        ("SCN0001", "balanced", "moderate__1.25"),
        ("SCN0002", "balanced", "aggressive__1.50"),
    ):
        for condition in ("CI", "OL", "FB", "BU"):
            pair = 1 if scenario == "SCN0001" else 2
            rows.append(
                {
                    "run_id": f"{scenario}__{av_profile}__{true_state}__{condition}",
                    "scenario_id": scenario,
                    "av_profile": av_profile,
                    "true_latent_state_id": true_state,
                    "true_hv_profile": true_state.split("__")[0],
                    "true_delay_nominal_s": 1.25 if pair == 1 else 1.5,
                    "information_condition": condition,
                    "final_av_action": "A1" if condition in {"CI", "BU"} else "A3",
                    "final_trigger_time_s": 0.0 if condition in {"CI", "BU"} else None,
                    "realised_hv_response": "H3" if pair == 2 else "H2",
                    "merge_completed": int(condition in {"CI", "BU"}),
                    "final_deferral": int(condition in {"OL", "FB"}),
                    "margin_violation": 0,
                    "critical_ttc": 0,
                    "conflict": int(
                        (pair == 1 and condition == "FB")
                        or (pair == 2 and condition == "BU")
                    ),
                    "prediction_error_any": int(condition == "BU" and pair == 2),
                    "prediction_opportunity": int(condition == "BU"),
                    "initiation_time_s": 0.5 if condition in {"CI", "BU"} else None,
                    "completion_time_s": 7.2 if condition in {"CI", "BU"} else None,
                    "waiting_time_s": 0.5 if condition in {"CI", "BU"} else None,
                    "temporary_wait_count": 1 if condition == "BU" else 0,
                    "delta_v_a_mps": 0.5 if condition in {"CI", "BU"} else 0.0,
                    "min_margin_m": 5.0 if condition in {"CI", "BU"} else None,
                    "min_ttc_s": 3.0 if condition in {"CI", "BU"} else None,
                    "av_control_effort_m2_s3": 1.0 if condition in {"CI", "BU"} else 0.0,
                    "hv_control_effort_m2_s3": 2.0 if condition in {"CI", "BU"} else 0.0,
                    "terminal_true_state_probability": 1.0 if condition == "CI" else (0.4 if condition == "BU" else 0.05),
                    "terminal_entropy_nats": 0.0 if condition == "CI" else (1.0 if condition == "BU" else 1.5),
                    "update_opportunities": 2 if condition == "BU" else 0,
                }
            )
    return pd.DataFrame(rows)


def test_condition_summary_uses_explicit_denominators():
    summary = condition_summary(_games())
    bu = summary.loc[summary["information_condition"] == "BU"].iloc[0]

    assert bu["run_count"] == 2
    assert bu["merge_completed_rate"] == pytest.approx(1.0)
    assert bu["conflict_rate"] == pytest.approx(0.5)
    assert bu["prediction_error_any_denominator"] == 2
    assert bu["min_margin_m_q05"] == pytest.approx(5.0)


def test_action_distribution_sums_to_one_within_condition_and_profile():
    distribution = action_distribution(_games())
    totals = distribution.groupby(["information_condition", "av_profile"])[
        "proportion"
    ].sum()

    assert ((totals - 1.0).abs() <= 1e-12).all()


def test_hv_response_distribution_retains_zero_support_categories():
    distribution = hv_response_distribution(_games())
    h1 = distribution[distribution["realised_hv_response"] == "H1"]

    assert not h1.empty
    assert (h1["count"] == 0).all()
    totals = distribution.groupby(
        ["information_condition", "av_profile", "true_hv_profile", "true_delay_nominal_s"]
    )["proportion"].sum()
    assert ((totals - 1.0).abs() <= 1e-12).all()


def test_matched_contrasts_report_symmetric_improvement_and_deterioration():
    contrasts = matched_contrasts(_games())
    conflict = contrasts.loc[
        (contrasts["contrast_id"] == "BU_minus_FB")
        & (contrasts["metric"] == "conflict")
    ].iloc[0]

    assert conflict["pair_count"] == 2
    assert conflict["improvement_count"] == 1
    assert conflict["deterioration_count"] == 1
    assert conflict["tie_count"] == 0
    assert conflict["mean_difference"] == pytest.approx(0.0)
    assert not any("p_value" in column for column in contrasts.columns)


def test_matched_contrasts_reject_duplicate_condition_cells():
    games = pd.concat([_games(), _games().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate matched design cell"):
        matched_contrasts(games)


def test_learning_summary_is_restricted_to_bu_and_reports_update_support():
    summary = learning_summary(_games())

    assert set(summary["true_hv_profile"]) == {"moderate", "aggressive"}
    assert (summary["run_count"] == 1).all()
    assert (summary["runs_with_update_opportunity"] == 1).all()
    assert (summary["terminal_true_state_probability_mean"] == 0.4).all()


def test_final_action_transitions_include_overall_changed_counts():
    transitions = final_action_transitions(_games())
    overall = transitions[
        (transitions["contrast_id"] == "BU_minus_FB")
        & (transitions["aggregation"] == "overall")
    ]

    assert overall["count"].sum() == 2
    assert overall.loc[overall["changed"] == 1, "count"].sum() == 2


def test_decision_sequence_patterns_preserve_complete_sequences():
    games = _games()
    bu_runs = games[games["information_condition"] == "BU"]["run_id"].tolist()
    decisions = pd.DataFrame(
        [
            {"run_id": bu_runs[0], "information_condition": "BU", "decision_epoch": 0, "selected_av_action": "A3"},
            {"run_id": bu_runs[0], "information_condition": "BU", "decision_epoch": 1, "selected_av_action": "A2"},
            {"run_id": bu_runs[1], "information_condition": "BU", "decision_epoch": 0, "selected_av_action": "A1"},
        ]
    )
    patterns = decision_sequence_patterns(games, decisions)
    overall = patterns[patterns["aggregation"] == "overall"]

    assert set(overall["action_sequence"]) == {"A3→A2", "A1"}
    assert overall["count"].sum() == 2


def test_belief_trajectory_summary_reports_joint_and_marginal_learning():
    games = _games()
    run_id = games[games["information_condition"] == "BU"].iloc[0]["run_id"]
    beliefs = pd.DataFrame(
        [
            {"run_id": run_id, "decision_epoch": 0, "decision_time_s": 0.0, "hv_profile": "moderate", "delay_nominal_s": 1.25, "posterior_probability": 0.6, "true_state": 1, "update_opportunity": 0, "terminal_only": 0},
            {"run_id": run_id, "decision_epoch": 0, "decision_time_s": 0.0, "hv_profile": "aggressive", "delay_nominal_s": 1.50, "posterior_probability": 0.4, "true_state": 0, "update_opportunity": 0, "terminal_only": 0},
            {"run_id": run_id, "decision_epoch": 1, "decision_time_s": 0.5, "hv_profile": "moderate", "delay_nominal_s": 1.25, "posterior_probability": 0.8, "true_state": 1, "update_opportunity": 1, "terminal_only": 0},
            {"run_id": run_id, "decision_epoch": 1, "decision_time_s": 0.5, "hv_profile": "aggressive", "delay_nominal_s": 1.50, "posterior_probability": 0.2, "true_state": 0, "update_opportunity": 1, "terminal_only": 0},
        ]
    )
    decisions = pd.DataFrame(
        [
            {"run_id": run_id, "information_condition": "BU", "decision_epoch": 0, "prediction_error": 1},
            {"run_id": run_id, "information_condition": "BU", "decision_epoch": 1, "prediction_error": 0},
        ]
    )
    summary = belief_trajectory_summary(games, beliefs, decisions)
    overall = summary[summary["aggregation"] == "overall"].sort_values("decision_epoch")

    assert overall.iloc[0]["true_joint_probability_mean"] == pytest.approx(0.6)
    assert overall.iloc[1]["true_joint_probability_mean"] == pytest.approx(0.8)
    assert overall.iloc[1]["true_profile_probability_mean"] == pytest.approx(0.8)
    assert overall.iloc[1]["true_delay_probability_mean"] == pytest.approx(0.8)
    assert overall.iloc[1]["prediction_error_rate"] == pytest.approx(0.0)


def test_efficiency_control_summary_retains_zero_effort_runs():
    summary = efficiency_control_summary(_games())
    ol_effort = summary[
        (summary["aggregation"] == "condition")
        & (summary["information_condition"] == "OL")
        & (summary["metric"] == "av_control_effort_m2_s3")
    ].iloc[0]

    assert ol_effort["denominator"] == 2
    assert ol_effort["nonzero_rate"] == pytest.approx(0.0)


def _case_games() -> pd.DataFrame:
    rows = []
    specifications = {
        "SCN0001": {
            "true": "aggressive__0.75",
            "actions": {"CI": "A2", "OL": "A2", "FB": "A2", "BU": "A2"},
            "margins": {"CI": 4.0, "OL": 2.0, "FB": 2.5, "BU": 3.0},
            "violations": {"CI": 0, "OL": 0, "FB": 0, "BU": 0},
            "posterior": {"CI": 1.0, "OL": 0.05, "FB": 0.05, "BU": 0.95},
        },
        "SCN0002": {
            "true": "aggressive__1.50",
            "actions": {"CI": "A2", "OL": "A1", "FB": "A1", "BU": "A2"},
            "margins": {"CI": 4.0, "OL": -0.5, "FB": -0.2, "BU": 3.5},
            "violations": {"CI": 0, "OL": 1, "FB": 1, "BU": 0},
            "posterior": {"CI": 1.0, "OL": 0.05, "FB": 0.05, "BU": 0.8},
        },
        "SCN0003": {
            "true": "moderate__1.25",
            "actions": {"CI": "A1", "OL": "A2", "FB": "A1", "BU": "A1"},
            "margins": {"CI": 8.0, "OL": 1.0, "FB": 6.0, "BU": 6.0},
            "violations": {"CI": 0, "OL": 0, "FB": 0, "BU": 0},
            "posterior": {"CI": 1.0, "OL": 0.6, "FB": 0.6, "BU": 0.7},
        },
    }
    for scenario, spec in specifications.items():
        profile, delay = spec["true"].split("__")
        for condition in ("CI", "OL", "FB", "BU"):
            rows.append(
                {
                    "run_id": f"{scenario}__efficiency_oriented__{spec['true']}__{condition}",
                    "scenario_id": scenario,
                    "av_profile": "efficiency_oriented",
                    "true_latent_state_id": spec["true"],
                    "true_hv_profile": profile,
                    "true_delay_nominal_s": float(delay),
                    "information_condition": condition,
                    "final_av_action": spec["actions"][condition],
                    "final_trigger_time_s": 1.0,
                    "realised_hv_response": "H3",
                    "merge_completed": 1,
                    "final_deferral": 0,
                    "min_margin_m": spec["margins"][condition],
                    "margin_violation": spec["violations"][condition],
                    "min_ttc_s": 3.0,
                    "terminal_true_state_probability": spec["posterior"][condition],
                    "terminal_entropy_nats": 0.5,
                    "update_opportunities": 2 if condition == "BU" else 0,
                }
            )
    return pd.DataFrame(rows)


def test_select_matched_case_examples_uses_deterministic_rules():
    scenarios = pd.DataFrame(
        [
            {"scenario_id": f"SCN000{i}", "rear_gap_initial_m": 45.0 + i, "closing_speed_initial_mps": 1.0, "safety_margin_initial_m": 2.0, "v_a_initial_mps": 25.0, "v_h_initial_mps": 26.0}
            for i in (1, 2, 3)
        ]
    )
    cases = select_matched_case_examples(_case_games(), scenarios)

    assert set(cases["case_id"]) == {"CASE01", "CASE02", "CASE03"}
    assert len(cases) == 6
    assert set(cases[cases["case_id"] == "CASE02"]["scenario_id"]) == {"SCN0002"}
    assert set(cases[cases["case_id"] == "CASE03"]["scenario_id"]) == {"SCN0003"}
