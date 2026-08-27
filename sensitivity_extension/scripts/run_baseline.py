from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.config import load_config
from av_hv_sim.identity import sha256_bytes, source_tree_sha256
from av_hv_sim.metadata import (
    SOURCE_HASH_INPUTS,
    build_environment_metadata,
    build_manifest,
    write_dictionary,
    write_json,
)
from av_hv_sim.orchestration import stream_scenarios
from av_hv_sim.scenario_design import generate_scenarios
from av_hv_sim.serialization import canonical_json_bytes
from av_hv_sim.staging import (
    assemble_csv_fragments,
    assemble_database_fragments,
    validate_fragment_checkpoint,
    write_fragment_checkpoint,
)
from av_hv_sim.validation import validate_database_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or resume the frozen 54,000-instance AV-HV baseline experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "frozen_config.json",
    )
    parser.add_argument(
        "--staging",
        type=Path,
        default=ROOT / "data" / "staging",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "baseline",
    )
    return parser.parse_args()


def _baseline_validation_markdown(
    *,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    validation: Mapping[str, Any],
    table_statistics: Mapping[str, Any],
    reassembly_matches: bool,
) -> str:
    lines = [
        "# Baseline Validation Report",
        "",
        f"**Overall status:** {'PASS' if validation['status'] == 'PASS' and reassembly_matches else 'FAIL'}",
        "",
        "## Experiment Identity",
        "",
        f"- Model version: `{config['model_version']}`",
        f"- Configuration status: `{config['config_status']}`",
        f"- Scenario bank: `{config['experiment']['scenario_bank_id']}`",
        f"- Master seed: `{config['master_seed']}`",
        f"- Scenarios: `{summary['scenario_count']}`",
        f"- Game instances: `{summary['run_count']}`",
        f"- Decision records: `{summary['decision_count']}`",
        f"- Deterministic second assembly: `{'MATCH' if reassembly_matches else 'MISMATCH'}`",
        "",
        "## Final Action Distribution",
        "",
        "| Action | Runs |",
        "|---|---:|",
    ]
    for action in config["av_actions"]["order"]:
        lines.append(f"| {action} | {summary['final_action_counts'].get(action, 0)} |")
    lines.extend(
        [
            "",
            "## Stable Scientific Tables",
            "",
            "| Table | Rows | Bytes | Content SHA-256 | File SHA-256 |",
            "|---|---:|---:|---|---|",
        ]
    )
    for table_name, stats in sorted(table_statistics.items()):
        lines.append(
            f"| {table_name} | {stats['row_count']} | {stats['byte_size']} | "
            f"`{stats['content_sha256']}` | `{stats['file_sha256']}` |"
        )
    lines.extend(
        [
            "",
            "## Relational and Methodological Checks",
            "",
            "| Check | Status | Details |",
            "|---|---|---|",
        ]
    )
    for check in validation["checks"]:
        details = check["details"].replace("|", "\\|")
        lines.append(f"| {check['name']} | {check['status']} | {details} |")
    lines.extend(
        [
            "",
            "The baseline was generated from the frozen configuration after two "
            "byte-identical pilot runs. No parameter was tuned to favour a substantive result.",
            "",
        ]
    )
    return "\n".join(lines)


def _summarise_final_database(
    data_directory: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    specs = config["output_tables"]
    scenarios = pd.read_csv(data_directory / specs["scenarios"]["filename"])
    games = pd.read_csv(data_directory / specs["game_instances"]["filename"])
    decisions = pd.read_csv(data_directory / specs["decisions"]["filename"])
    return {
        "scenario_count": int(len(scenarios)),
        "run_count": int(len(games)),
        "decision_count": int(len(decisions)),
        "final_action_counts": {
            str(key): int(value)
            for key, value in games["final_av_action"].value_counts().sort_index().items()
        },
        "decision_action_counts": {
            str(key): int(value)
            for key, value in decisions["selected_av_action"].value_counts().sort_index().items()
        },
        "condition_counts": {
            str(key): int(value)
            for key, value in games["information_condition"].value_counts().sort_index().items()
        },
        "terminal_status_counts": {
            str(key): int(value)
            for key, value in games["run_status"].value_counts().sort_index().items()
        },
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    if config["config_status"] != "frozen":
        raise SystemExit("Production requires config_status='frozen'.")

    scenario_count = int(config["experiment"]["scenario_count"])
    expected_runs = int(config["experiment"]["expected_run_count"])
    if expected_runs % scenario_count:
        raise SystemExit("Expected run count is not divisible by scenario count.")
    runs_per_scenario = expected_runs // scenario_count
    scenarios = generate_scenarios(config, scenario_count)
    staging_root = args.staging.resolve()
    output_directory = args.output.resolve()
    metadata_directory = ROOT / "metadata"
    logs_directory = ROOT / "logs"
    logs_directory.mkdir(parents=True, exist_ok=True)
    log_path = logs_directory / "production_run.log"

    def log(message: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"{timestamp} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")

    source_hash = source_tree_sha256(ROOT, SOURCE_HASH_INPUTS)
    config_hash = sha256_bytes(canonical_json_bytes(config))
    free_bytes = shutil.disk_usage(ROOT).free
    if free_bytes < 2_000_000_000:
        raise SystemExit(
            f"At least 2 GB free disk space is required; observed {free_bytes} bytes."
        )

    started = perf_counter()
    log(
        f"baseline_start seed={config['master_seed']} scenarios={scenario_count} "
        f"expected_runs={expected_runs} source_tree_sha256={source_hash} "
        f"config_sha256={config_hash} free_bytes={free_bytes}"
    )
    fragment_directories: list[Path] = []
    completed = 0
    resumed = 0
    for index, scenario in enumerate(scenarios, start=1):
        fragment_directory = staging_root / scenario.scenario_id
        fragment_directories.append(fragment_directory)
        if validate_fragment_checkpoint(
            fragment_directory,
            expected_scenario_id=scenario.scenario_id,
            config_sha256=config_hash,
            source_tree_sha256=source_hash,
            config=config,
        ):
            resumed += 1
        else:
            streamed = stream_scenarios(
                config=config,
                output_directory=fragment_directory,
                scenarios=(scenario,),
                expected_run_count=runs_per_scenario,
            )
            write_fragment_checkpoint(
                fragment_directory,
                scenario_id=scenario.scenario_id,
                config_sha256=config_hash,
                source_tree_sha256=source_hash,
                table_statistics=streamed.table_statistics,
            )
        completed += 1
        if index == 1 or index == scenario_count or index % 10 == 0:
            log(
                f"scenario_fragments completed={completed}/{scenario_count} "
                f"resumed={resumed} elapsed_seconds={perf_counter() - started:.3f}"
            )

    log("assembly_start")
    table_stats = assemble_database_fragments(
        fragment_directories, output_directory, config
    )
    reassembly_matches = True
    for table_name, original in table_stats.items():
        spec = config["output_tables"][table_name]
        check_path = output_directory / (spec["filename"] + ".reassembly_check")
        rebuilt = assemble_csv_fragments(
            tuple(directory / spec["filename"] for directory in fragment_directories),
            check_path,
            spec["compression"],
            config["serialization"],
        )
        reassembly_matches &= (
            original.content_sha256 == rebuilt.content_sha256
            and original.file_sha256 == rebuilt.file_sha256
            and original.row_count == rebuilt.row_count
        )
        check_path.unlink(missing_ok=True)
    log(f"assembly_complete deterministic_reassembly_match={int(reassembly_matches)}")

    validation_report = validate_database_directory(
        output_directory,
        config,
        expected_scenarios=scenario_count,
        expected_runs=expected_runs,
    )
    summary = _summarise_final_database(output_directory, config)
    elapsed = perf_counter() - started
    summary["elapsed_seconds"] = elapsed
    summary["runs_per_second"] = expected_runs / elapsed if elapsed else None
    summary["resumed_fragment_count"] = resumed
    summary["generated_fragment_count"] = scenario_count - resumed
    summary["deterministic_reassembly_match"] = reassembly_matches
    summary["table_statistics"] = {
        name: asdict(stats) for name, stats in sorted(table_stats.items())
    }
    summary["validation"] = validation_report.as_dict()

    dictionary_path = metadata_directory / "dictionary.csv"
    dictionary_stats = write_dictionary(config, dictionary_path)
    environment = build_environment_metadata(
        project_root=ROOT, config=config, config_path=config_path
    )
    run_metadata = {
        "experiment": summary,
        "environment": environment,
        "dictionary": asdict(dictionary_stats),
    }
    write_json(metadata_directory / "run_metadata.json", run_metadata)
    report_path = logs_directory / "baseline_validation_report.md"
    report_path.write_text(
        _baseline_validation_markdown(
            config=config,
            summary=summary,
            validation=validation_report.as_dict(),
            table_statistics=summary["table_statistics"],
            reassembly_matches=reassembly_matches,
        ),
        encoding="utf-8",
        newline="\n",
    )
    manifest = build_manifest(
        run_root=ROOT,
        config=config,
        source_hash=source_hash,
        table_statistics=table_stats,
        additional_files=(
            ROOT / "config" / "config.json",
            ROOT / "config" / "frozen_config.json",
            ROOT / "config" / "config.schema.json",
            dictionary_path,
            report_path,
            ROOT / "requirements.txt",
            ROOT / "pyproject.toml",
        ),
    )
    # Final data files live below data/baseline rather than the generic data root.
    stable = manifest["stable_files"]
    for relative in list(stable):
        if relative.startswith("data/") and not relative.startswith("data/baseline/"):
            stable["data/baseline/" + relative.removeprefix("data/")] = stable.pop(relative)
    write_json(metadata_directory / "manifest.json", manifest)

    passed = validation_report.passed and reassembly_matches
    log(
        f"baseline_complete status={'PASS' if passed else 'FAIL'} runs={expected_runs} "
        f"elapsed_seconds={elapsed:.3f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
