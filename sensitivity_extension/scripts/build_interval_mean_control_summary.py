#!/usr/bin/env python3
"""Analyse and append the formal zero-noise interval-mean control execution.

The compact release does not retain every historical row-level sensitivity
execution. This script therefore analyses only the newly added formal control
and appends its exact row to the already validated aggregate tables. Existing
historical rows are preserved byte-for-value.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.sensitivity import load_registry
from av_hv_sim.sensitivity_analysis import _validated_execution_dir, analyse_execution, core_table

VARIANT_ID = "observation_interval_mean_control"
SEED = 0
TABLES = ROOT / "analysis" / "sensitivity" / "tables"


def replace_variant_rows(path: Path, new_rows: pd.DataFrame) -> None:
    existing = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    if not existing.empty and "variant_id" in existing.columns:
        existing = existing[existing.variant_id != VARIANT_ID]
    pd.concat([existing, new_rows], ignore_index=True, sort=False).to_csv(path, index=False, lineterminator="\n")


def main() -> None:
    registry = load_registry(ROOT / "config" / "sensitivity" / "sensitivity_registry.json")
    variants = [v for v in registry["variants"] if v["variant_id"] == VARIANT_ID]
    if len(variants) != 1:
        raise RuntimeError(f"Expected one registered {VARIANT_ID}; found {len(variants)}")
    variant = variants[0]
    if variant.get("observation_likelihood_mode") != "interval_mean":
        raise RuntimeError("Control must use interval_mean observation likelihood mode")
    if float(variant.get("observation_noise_std_mps2", -1)) != 0.0:
        raise RuntimeError("Control must have sigma = 0")

    directory = _validated_execution_dir(ROOT, variant, SEED)
    frames = analyse_execution(directory, VARIANT_ID, SEED)
    control_core = core_table(
        frames["condition"], frames["matched"], frames["learning"], frames["prediction"]
    )

    mappings = {
        "execution_condition_summary.csv": frames["condition"],
        "execution_matched_contrasts.csv": frames["matched"],
        "execution_prediction_summary.csv": frames["prediction"],
        "execution_learning_summary.csv": frames["learning"],
        "core_conclusion_stability.csv": control_core,
    }
    for name, frame in mappings.items():
        replace_variant_rows(TABLES / name, frame)

    control_core.to_csv(TABLES / "observation_interval_mean_control_summary.csv", index=False, lineterminator="\n")
    print(control_core.to_string(index=False))


if __name__ == "__main__":
    main()
