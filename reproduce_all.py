#!/usr/bin/env python3
"""End-to-end reproduction entry point for the AV–HV computational study.

The compact release ships source/configuration, authoritative scenario/audit
sources, and frozen reference analysis outputs. Full row-level baseline and
sensitivity outputs are regenerated when the corresponding stages are run.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline_frozen" / "AV_HV_baseline_database_v1"
SENS = ROOT / "sensitivity_extension"


def run(cmd: list[str], cwd: Path, env_extra: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print(f"[run] cwd={cwd} :: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def tests() -> None:
    run([sys.executable, "-m", "pytest", "-q"], BASE, {"PYTHONPATH": "src"})
    run([sys.executable, "-m", "pytest", "-q"], SENS, {"PYTHONPATH": "src"})


def baseline() -> None:
    run([sys.executable, "scripts/run_baseline.py"], BASE, {"PYTHONPATH": "src"})
    run([sys.executable, "scripts/analyze_baseline.py"], BASE, {"PYTHONPATH": "src"})
    run([sys.executable, "scripts/validate_database.py"], BASE, {"PYTHONPATH": "src"})
    target = SENS / "data" / "baseline"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(BASE / "data" / "baseline", target)
    print(f"[sync] authoritative regenerated baseline copied to {target}", flush=True)


def sensitivity(workers: int) -> None:
    required = [
        SENS / "data" / "baseline" / "game_instances.csv",
        SENS / "data" / "baseline" / "decisions.csv",
        SENS / "data" / "baseline" / "beliefs.csv",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit(
            "Sensitivity execution requires the regenerated baseline. Run "
            "`python reproduce_all.py --baseline` first. Missing: " + ", ".join(missing)
        )
    run(
        [sys.executable, "scripts/run_sensitivity.py", "--workers", str(workers)],
        SENS,
        {"PYTHONPATH": "src"},
    )


def analysis() -> None:
    # Core scientific analysis and supporting audit tables.
    run([sys.executable, "scripts/analyze_sensitivity.py"], SENS, {"PYTHONPATH": "src"})
    run([sys.executable, "scripts/build_sensitivity_tables.py"], SENS, {"PYTHONPATH": "src"})
    run([sys.executable, "scripts/build_interval_mean_control_summary.py"], SENS, {"PYTHONPATH": "src"})
    run([sys.executable, "scripts/build_manuscript_results_source_data.py"], SENS)
    run([sys.executable, "scripts/build_aap_reader_figures.py"], SENS)
    run([sys.executable, "scripts/build_final_manuscript_figures.py"], SENS)
    # Fail-closed aggregate validation is meaningful only when all registered
    # executions are present; the compact release intentionally retains one
    # zero-noise control execution plus frozen aggregate references.
    sensitivity_data = SENS / "data" / "sensitivity"
    registry = json.loads(
        (SENS / "config" / "sensitivity" / "sensitivity_registry.json").read_text(
            encoding="utf-8"
        )
    )
    expected_executions = int(registry["design"]["execution_count"])
    completed_executions = len(list(sensitivity_data.rglob("complete.json")))
    if completed_executions == expected_executions:
        run([sys.executable, "scripts/validate_sensitivity_aggregate.py"], SENS, {"PYTHONPATH": "src"})
    else:
        print(
            "[skip] aggregate sensitivity validation requires "
            f"{expected_executions} complete executions; found {completed_executions}",
            flush=True,
        )
    # Publication tests include the read-only release validator, so refresh the
    # manifest only after every analysis/validation artifact has been written.
    run([sys.executable, "build_release_manifest.py"], ROOT)
    run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_publication_figure_source_data.py"],
        SENS,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tests-only", action="store_true", help="Run baseline and sensitivity test suites only.")
    p.add_argument("--baseline", action="store_true", help="Regenerate, analyse and validate the authoritative baseline.")
    p.add_argument("--sensitivity", action="store_true", help="Run all 71 registered sensitivity/robustness executions.")
    p.add_argument("--analysis", action="store_true", help="Regenerate analysis tables, publication figures and audit source data.")
    p.add_argument("--all", action="store_true", help="Run tests, baseline, sensitivity and analysis in order.")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if not any((a.tests_only, a.baseline, a.sensitivity, a.analysis, a.all)):
        p.print_help(); return 0
    if a.tests_only or a.all: tests()
    if a.baseline or a.all: baseline()
    if a.sensitivity or a.all: sensitivity(a.workers)
    if a.analysis or a.all: analysis()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
