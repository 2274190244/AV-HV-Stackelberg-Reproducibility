#!/usr/bin/env python3
"""Read-only release validator; optionally write a Markdown report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline_frozen" / "AV_HV_baseline_database_v1"
SENS = ROOT / "sensitivity_extension"
MANUSCRIPT = SENS / "analysis" / "manuscript_results"
PUBLICATION = SENS / "analysis" / "publication_figures"
CHECKS: list[tuple[str, bool, str]] = []


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))


def require_files(prefix: str, root: Path, names: list[str]) -> None:
    for name in names:
        path = root / name
        add(f"{prefix}:{name}", path.is_file(), str(path.relative_to(ROOT)))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def validate_sources() -> None:
    require_files("baseline", BASE, [
        "config/frozen_config.json", "scripts/run_baseline.py",
        "scripts/analyze_baseline.py", "src/av_hv_sim/conditions.py",
        "requirements.txt",
    ])
    require_files("baseline_upstream", BASE / "analysis" / "tables", [
        "condition_summary.csv", "stratified_outcome_summary.csv",
        "action_distribution.csv", "final_action_transitions.csv",
        "matched_contrasts.csv", "matched_primary_pairs.csv",
    ])
    require_files("sensitivity", SENS, [
        "config/sensitivity/sensitivity_registry.json",
        "config/sensitivity/noise_seeds.json", "scripts/run_sensitivity.py",
        "scripts/analyze_sensitivity.py", "scripts/build_aap_reader_figures.py",
        "scripts/build_manuscript_results_source_data.py",
        "scripts/build_final_manuscript_figures.py",
        "src/av_hv_sim/sensitivity.py", "src/av_hv_sim/robustness.py",
        "requirements.txt",
    ])
    require_files("analysis", SENS / "analysis" / "sensitivity" / "tables", [
        "belief_diagnostics_by_variant.csv",
        "outcome_summary_by_variant_condition.csv",
        "primary_matched_contrasts_by_variant.csv",
        "policy_transitions_vs_baseline.csv", "waiting_interaction_results.csv",
        "numerical_and_bank_convergence.csv", "validation_summary.csv",
    ])
    require_files("manuscript_source", MANUSCRIPT / "source_data", [
        "table_4_baseline_outcomes.csv", "table_5_ci_heterogeneity.csv",
        "table_6_matched_contrasts.csv", "table_7_selected_sensitivity.csv",
        "figure_4_action_distribution.csv", "baseline_final_action_transitions.csv",
        "baseline_binary_transition_claims.csv", "rq1_ci_outcome_coverage.csv",
        "rq2_prediction_error_exposure.csv", "manuscript_results_source_index.csv",
    ])
    require_files("publication", PUBLICATION, [
        "publication_figure_inventory.csv", "figure_r4_observation_noise.png",
    ])
    require_files("supporting_figure", SENS / "analysis" / "sensitivity" / "figures", [
        "figure_s3_noise_median_iqr.png",
    ])
    require_files("assembly", MANUSCRIPT / "figures", [
        "figure_9_observation_noise_and_mismatch.png",
        "figure_9_observation_noise_and_mismatch.pdf",
        "figure_10_waiting_and_design_robustness.png",
        "figure_10_waiting_and_design_robustness.pdf",
        "final_figure_assembly_manifest.csv",
    ])
    require_files("release", ROOT, [
        "README.md", "TEST_SUMMARY.txt", "reproduce_all.py",
        "build_release_manifest.py", "verify_release_manifest.py",
        "metadata/release_file_manifest.csv", "metadata/release_manifest_info.json",
    ])


def validate_table_exports() -> None:
    table6 = MANUSCRIPT / "source_data" / "table_6_matched_contrasts.csv"
    required6 = [
        "contrast_id", "contrast", "matched_run_pairs_n", "completion_pp",
        "final_deferral_pp", "rear_margin_violation_pp",
        "final_action_changes_n", "final_action_change_pct",
        "prediction_error_pp",
    ]
    if table6.is_file():
        rows = read_csv(table6)
        add("table_6:three_contrasts", len(rows) == 3, f"rows={len(rows)}")
        add("table_6:exact_schema", list(rows[0]) == required6 if rows else False,
            ",".join(rows[0]) if rows else "empty")
    table7 = MANUSCRIPT / "source_data" / "table_7_selected_sensitivity.csv"
    if table7.is_file():
        rows = read_csv(table7)
        add("table_7:nine_selected_variants", len(rows) == 9, f"rows={len(rows)}")
        required7 = {"variant_id", "variant_label", "bu_completion_pct",
                     "bu_rear_margin_violation_pct", "bu_minus_fb_completion_pp",
                     "bu_minus_fb_action_change_pct"}
        add("table_7:exact_schema", set(rows[0]) == required7 if rows else False,
            ",".join(rows[0]) if rows else "empty")


def validate_publication_artifacts() -> None:
    s3 = SENS / "analysis" / "sensitivity" / "figures" / "figure_s3_noise_median_iqr.png"
    r4 = PUBLICATION / "figure_r4_observation_noise.png"
    if s3.is_file() and r4.is_file():
        add("supporting_figure_s3:canonical_r4_alias", sha256(s3) == sha256(r4),
            f"S3={sha256(s3)}; R4={sha256(r4)}")

    assembly = MANUSCRIPT / "figures" / "final_figure_assembly_manifest.csv"
    if assembly.is_file():
        rows = read_csv(assembly)
        add("assembly_manifest:four_panels", len(rows) == 4, f"rows={len(rows)}")
        valid = True
        for row in rows:
            for file_key, hash_key in [
                ("source_file", "source_sha256"),
                ("output_png", "output_png_sha256"),
                ("output_pdf", "output_pdf_sha256"),
            ]:
                path = SENS / row[file_key]
                valid = valid and path.is_file() and sha256(path) == row[hash_key]
        add("assembly_manifest:hashes", valid, "sources and assembled outputs")

    figure10 = MANUSCRIPT / "figures" / "figure_10_waiting_and_design_robustness.png"
    if figure10.is_file():
        with Image.open(figure10) as image:
            pixels = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            size = image.size
        add("figure_10:exact_layout_size", size == (2200, 2043), str(size))
        add("figure_10:exact_layout_pixels",
            pixels == "89569981573b7fb615fc937cf23969a20c79858dae31521127de8d197bf173d7",
            pixels)


def validate_release_manifest() -> None:
    manifest = ROOT / "metadata" / "release_file_manifest.csv"
    if not manifest.is_file():
        add("release_manifest:present", False, str(manifest))
        return
    rows = read_csv(manifest)
    expected: dict[str, tuple[int, str]] = {}
    for path in ROOT.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in {"metadata/release_file_manifest.csv", "metadata/release_manifest_info.json"}:
            continue
        expected[rel] = (path.stat().st_size, sha256(path))
    recorded = {row["path"]: (int(row["bytes"]), row["sha256"]) for row in rows}
    add("release_manifest:file_set", set(recorded) == set(expected),
        f"recorded={len(recorded)}; actual={len(expected)}")
    add("release_manifest:hashes", recorded == expected, "byte counts and SHA-256")
    info = ROOT / "metadata" / "release_manifest_info.json"
    if info.is_file():
        data = json.loads(info.read_text(encoding="utf-8"))
        add("release_manifest:info_count",
            data.get("file_count_excluding_manifest_metadata") == len(expected),
            str(data.get("file_count_excluding_manifest_metadata")))


def report_text() -> str:
    passed = sum(ok for _, ok, _ in CHECKS)
    status = "PASS" if passed == len(CHECKS) else "FAIL"
    lines = ["# Final Release Validation", "",
             f"Overall: **{status}** - {passed}/{len(CHECKS)} checks passed.", "",
             "| Check | Status | Detail |", "|---|---|---|"]
    lines.extend(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |"
                 for name, ok, detail in CHECKS)
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", nargs="?", const="FINAL_RELEASE_VALIDATION.md",
                        help="write the validation report to PATH (default name if omitted)")
    args = parser.parse_args()
    validate_sources()
    validate_table_exports()
    validate_publication_artifacts()
    validate_release_manifest()
    text = report_text()
    print(text.splitlines()[2])
    if args.write_report:
        output = Path(args.write_report)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"Report written: {output}")
    return 0 if all(ok for _, ok, _ in CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
