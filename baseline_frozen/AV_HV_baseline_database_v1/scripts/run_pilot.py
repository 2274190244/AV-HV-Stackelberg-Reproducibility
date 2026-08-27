from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.config import load_config
from av_hv_sim.metadata import (
    build_environment_metadata,
    build_manifest,
    derive_execution_config,
    write_dictionary,
    write_json,
)
from av_hv_sim.orchestration import ExperimentSummary, run_experiment
from av_hv_sim.serialization import canonical_pretty_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen-size 50-scenario AV-HV pilot experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "config.json",
        help="Complete candidate baseline configuration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New run root containing data, metadata, configuration, and logs.",
    )
    return parser.parse_args()


def _write_snapshot(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_pretty_json_bytes(value, indent=2))
    temporary.replace(path)


def _validation_markdown(
    summary: ExperimentSummary, config: Mapping[str, Any]
) -> str:
    lines = [
        "# Pilot Validation Report",
        "",
        f"**Overall status:** {'PASS' if summary.validation.passed else 'FAIL'}",
        "",
        "## Experiment Identity",
        "",
        f"- Design variant: `{config['experiment']['design_variant']}`",
        f"- Scenario bank: `{config['experiment']['scenario_bank_id']}`",
        f"- Master seed: `{config['master_seed']}`",
        f"- Scenarios: `{summary.scenario_count}`",
        f"- Game instances: `{summary.run_count}`",
        f"- Decisions: `{summary.decision_count}`",
        "",
        "## Action Support",
        "",
        "| Action | Final selections | All decision selections |",
        "|---|---:|---:|",
    ]
    for action in config["av_actions"]["order"]:
        lines.append(
            f"| {action} | {summary.final_action_counts.get(action, 0)} | "
            f"{summary.decision_action_counts.get(action, 0)} |"
        )
    lines.extend(
        [
            "",
            "## Condition Balance",
            "",
            "| Condition | Runs |",
            "|---|---:|",
        ]
    )
    for condition in config["experiment"]["information_condition_order"]:
        lines.append(f"| {condition} | {summary.condition_counts.get(condition, 0)} |")
    lines.extend(
        [
            "",
            "## Relational and Methodological Checks",
            "",
            "| Check | Status | Details |",
            "|---|---|---|",
        ]
    )
    for check in summary.validation.checks:
        details = check.details.replace("|", "\\|")
        lines.append(f"| {check.name} | {check.status} | {details} |")
    lines.extend(
        [
            "",
            "The pilot is a software and design verification experiment. It is not used "
            "to tune model parameters or to select a preferred substantive result.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_root = args.output.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_root}")

    baseline = load_config(args.config.resolve())
    scenario_count = int(baseline["experiment"]["pilot_scenario_count"])
    expected_runs = int(baseline["experiment"]["expected_pilot_run_count"])
    seed = int(baseline["master_seed"])
    pilot_config = derive_execution_config(
        baseline,
        scenario_count=scenario_count,
        expected_run_count=expected_runs,
        design_variant="pilot",
        scenario_bank_id=f"pilot_lhs_{scenario_count}_seed_{seed}_v1",
        config_status="pilot",
    )

    data_dir = output_root / "data"
    metadata_dir = output_root / "metadata"
    config_dir = output_root / "config"
    logs_dir = output_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "run.log"

    def log(message: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"{timestamp} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")

    config_snapshot = config_dir / "pilot_config.json"
    schema_snapshot = config_dir / "config.schema.json"
    _write_snapshot(config_snapshot, pilot_config)
    schema_snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config.resolve().with_name("config.schema.json"), schema_snapshot)
    dictionary_path = metadata_dir / "dictionary.csv"
    dictionary_stats = write_dictionary(pilot_config, dictionary_path)

    log(f"pilot_start seed={seed} scenarios={scenario_count} expected_runs={expected_runs}")

    progress_interval = max(1, scenario_count // 10)

    def progress(completed: int, total: int, elapsed: float) -> None:
        if completed == 1 or completed == total or completed % progress_interval == 0:
            log(
                f"progress scenarios={completed}/{total} "
                f"elapsed_seconds={elapsed:.3f}"
            )

    summary = run_experiment(
        config=pilot_config,
        output_directory=data_dir,
        scenario_count=scenario_count,
        expected_run_count=expected_runs,
        progress=progress,
    )
    environment = build_environment_metadata(
        project_root=ROOT,
        config=pilot_config,
        config_path=config_snapshot,
    )
    run_metadata = {
        "experiment": summary.as_dict(),
        "environment": environment,
        "dictionary": {
            "filename": dictionary_stats.filename,
            "row_count": dictionary_stats.row_count,
            "byte_size": dictionary_stats.byte_size,
            "content_sha256": dictionary_stats.content_sha256,
            "file_sha256": dictionary_stats.file_sha256,
        },
    }
    run_metadata_path = metadata_dir / "run_metadata.json"
    write_json(run_metadata_path, run_metadata)

    report_path = logs_dir / "pilot_validation_report.md"
    report_path.write_text(
        _validation_markdown(summary, pilot_config), encoding="utf-8", newline="\n"
    )
    manifest = build_manifest(
        run_root=output_root,
        config=pilot_config,
        source_hash=environment["source_tree_sha256"],
        table_statistics=summary.table_statistics,
        additional_files=(
            config_snapshot,
            schema_snapshot,
            dictionary_path,
            report_path,
        ),
    )
    write_json(metadata_dir / "manifest.json", manifest)
    log(
        f"pilot_complete status={'PASS' if summary.validation.passed else 'FAIL'} "
        f"runs={summary.run_count} elapsed_seconds={summary.elapsed_seconds:.3f}"
    )
    return 0 if summary.validation.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
