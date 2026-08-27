"""Exact Latin-hypercube scenario-bank construction."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.stats import qmc

from .models import Scenario


def generate_scenarios(config: Mapping[str, Any], count: int) -> list[Scenario]:
    """Generate scenarios in the sampler's original row order using Equation (3a)-(3b)."""

    if count <= 0:
        raise ValueError("Scenario count must be positive")

    lhs = config["lhs"]
    if int(lhs["d"]) != 3:
        raise ValueError("This model requires exactly three LHS dimensions")
    sampler = qmc.LatinHypercube(
        d=int(lhs["d"]),
        scramble=bool(lhs["scramble"]),
        strength=int(lhs["strength"]),
        optimization=lhs["optimization"],
        rng=np.random.default_rng(int(config["master_seed"])),
    )
    unit = sampler.random(n=count)
    dimension_order = lhs["dimension_order"]
    lower = np.array([lhs["bounds"][name][0] for name in dimension_order], dtype=float)
    upper = np.array([lhs["bounds"][name][1] for name in dimension_order], dtype=float)
    scaled = qmc.scale(unit, lower, upper)

    experiment = config["experiment"]
    model = config["model"]
    prefix = lhs["scenario_id_prefix"]
    width = int(lhs["scenario_id_width"])
    start = int(lhs["scenario_id_start"])
    standstill = float(model["standstill_spacing_m"])
    headway = float(model["rear_time_headway_s"])
    vehicle_length = float(model["vehicle_length_m"])
    x_h0 = float(model["initial_hv_position_m"])

    scenarios: list[Scenario] = []
    for row_index, (unit_row, scaled_row) in enumerate(zip(unit, scaled, strict=True)):
        v_a0, closing0, margin0 = map(float, scaled_row)
        v_h0 = v_a0 + closing0
        required0 = standstill + headway * v_h0
        gap0 = margin0 + required0
        x_a0 = x_h0 + gap0 + vehicle_length
        scenario_number = start + row_index
        scenarios.append(
            Scenario(
                scenario_id=f"{prefix}{scenario_number:0{width}d}",
                scenario_bank_id=experiment["scenario_bank_id"],
                design_variant=experiment["design_variant"],
                master_seed=int(config["master_seed"]),
                lhs_row_index=row_index,
                lhs_unit=tuple(float(value) for value in unit_row),
                v_a0=v_a0,
                closing_speed0=closing0,
                margin0=margin0,
                v_h0=v_h0,
                required_gap0=required0,
                gap0=gap0,
                x_h0=x_h0,
                x_a0=x_a0,
                vehicle_length=vehicle_length,
            )
        )
    return scenarios

