from pathlib import Path
import hashlib
import subprocess
import sys

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "analysis" / "publication_figures" / "source_data" / "figure_r7_belief_learning_robustness.csv"
R4 = ROOT / "analysis" / "publication_figures" / "source_data" / "figure_r4_observation_noise.csv"
R5 = ROOT / "analysis" / "publication_figures" / "source_data" / "figure_r5_mismatch_effects.csv"
RESULTS = ROOT / "analysis" / "manuscript_results" / "source_data"
FINAL_FIGURES = ROOT / "analysis" / "manuscript_results" / "figures"


def test_r7_uses_one_declared_reporting_set():
    d = pd.read_csv(R7)
    assert set(d["reporting_set"].unique()) == {"update_opportunity"}


def test_r7_execution_counts_are_not_doubled():
    d = pd.read_csv(R7)
    counts = d.groupby("variant_id")["n_executions"].first()
    stochastic = {
        "observation_noise_025",
        "observation_noise_050",
        "observation_noise_100",
        "joint_noise050_mismatch_adverse",
    }
    for variant, n in counts.items():
        assert int(n) == (10 if variant in stochastic else 1)


def test_manuscript_results_traceability_files_exist_and_are_nonempty():
    required = {
        "table_4_baseline_outcomes.csv",
        "table_5_ci_heterogeneity.csv",
        "figure_4_action_distribution.csv",
        "baseline_final_action_transitions.csv",
        "baseline_binary_transition_claims.csv",
        "table_6_matched_contrasts.csv",
        "table_7_selected_sensitivity.csv",
        "manuscript_results_source_index.csv",
    }
    for name in required:
        p = RESULTS / name
        assert p.is_file(), name
        assert len(pd.read_csv(p)) > 0, name


def test_observation_noise_uses_matched_interval_mean_control():
    data = pd.read_csv(R4)
    control = data[data["sigma"] == 0.0]
    assert len(control) == 4
    assert set(control["variant_id"]) == {"observation_interval_mean_control"}
    assert set(data["observation_likelihood_mode"]) == {"interval_mean"}
    assert set(control["reference_role"]) == {"matched_zero_noise_control"}
    assert not (data["variant_id"] == "baseline").any()
    canonical_s3 = ROOT / "analysis" / "sensitivity" / "figures" / "figure_s3_noise_median_iqr.png"
    reader_r4 = ROOT / "analysis" / "publication_figures" / "figure_r4_observation_noise.png"
    assert canonical_s3.read_bytes() == reader_r4.read_bytes()


def test_joint_noise_mismatch_uses_adverse_mismatch_reference():
    data = pd.read_csv(R5)
    joint = data[data["variant_id"] == "joint_noise050_mismatch_adverse"]
    assert len(joint) == 10
    assert set(joint["reference_variant_id"]) == {"mismatch_adverse"}
    pure = data[data["variant_id"] != "joint_noise050_mismatch_adverse"]
    assert set(pure["reference_variant_id"]) == {"baseline"}


def test_exact_table_6_and_table_7_exports_match_manuscript_rows():
    table6 = pd.read_csv(RESULTS / "table_6_matched_contrasts.csv")
    assert table6.columns.tolist() == [
        "contrast_id",
        "contrast",
        "matched_run_pairs_n",
        "completion_pp",
        "final_deferral_pp",
        "rear_margin_violation_pp",
        "final_action_changes_n",
        "final_action_change_pct",
        "prediction_error_pp",
    ]
    assert table6["contrast"].tolist() == ["FB - OL", "BU - FB", "CI - BU"]
    assert table6["completion_pp"].round(3).tolist() == [0.015, 0.067, 3.644]
    assert table6["final_deferral_pp"].round(3).tolist() == [-0.015, -0.067, -3.644]
    assert table6["rear_margin_violation_pp"].round(3).tolist() == [-0.007, -0.022, -0.081]
    assert table6["final_action_changes_n"].tolist() == [81, 32, 821]
    assert table6["prediction_error_pp"].round(3).tolist() == [8.578, -8.467, -2.348]
    table7 = pd.read_csv(RESULTS / "table_7_selected_sensitivity.csv")
    assert len(table7) == 9
    assert table7.iloc[0]["variant_label"] == "Baseline"
    assert table7.iloc[-1]["variant_label"] == "Amplified execution mismatch"
    assert round(float(table7.iloc[-1]["bu_rear_margin_violation_pct"]), 3) == 3.156


def test_final_manuscript_figure_assembly_exists(tmp_path):
    for name in [
        "figure_9_observation_noise_and_mismatch.png",
        "figure_9_observation_noise_and_mismatch.pdf",
        "figure_10_waiting_and_design_robustness.png",
        "figure_10_waiting_and_design_robustness.pdf",
        "final_figure_assembly_manifest.csv",
    ]:
        path = FINAL_FIGURES / name
        assert path.is_file() and path.stat().st_size > 0, name

    figure10 = Image.open(FINAL_FIGURES / "figure_10_waiting_and_design_robustness.png").convert("RGB")
    assert figure10.size == (2200, 2043)
    assert hashlib.sha256(figure10.tobytes()).hexdigest() == (
        "89569981573b7fb615fc937cf23969a20c79858dae31521127de8d197bf173d7"
    )

    index = pd.read_csv(RESULTS / "manuscript_results_source_index.csv")
    assert (index["manuscript_item"] == "Figure 4. Final-action distribution").any()
    assert (RESULTS / "figure_4_action_distribution.csv").is_file()

    release_root = ROOT.parent
    validator = release_root / "validate_executable_release.py"
    default_report = release_root / "FINAL_RELEASE_VALIDATION.md"
    assert not default_report.exists()
    result = subprocess.run(
        [sys.executable, str(validator)],
        cwd=release_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not default_report.exists()

    explicit_report = tmp_path / "validation.md"
    result = subprocess.run(
        [sys.executable, str(validator), "--write-report", str(explicit_report)],
        cwd=release_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = explicit_report.read_text(encoding="utf-8")
    for required in [
        "table_6_matched_contrasts.csv",
        "table_7_selected_sensitivity.csv",
        "figure_9_observation_noise_and_mismatch.png",
        "figure_10_waiting_and_design_robustness.png",
        "final_figure_assembly_manifest.csv",
        "release_manifest",
    ]:
        assert required in report
