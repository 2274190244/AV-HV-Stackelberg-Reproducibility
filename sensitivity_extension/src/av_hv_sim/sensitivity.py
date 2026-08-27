"""Registered sensitivity/robustness execution with matched scenario reuse."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, Mapping, Sequence

import jsonschema
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .conditions import run_scenario_profile_block
from .config import validate_config
from .identity import sha256_file
from .models import Scenario
from .robustness import OBSERVATION_NOISE_KEY_VERSION, build_execution_config
from .serialization import canonical_json_bytes
from .solver import latent_states_from_config
from .writers import (
    TableStatistics,
    _CanonicalCsvStream,
    _belief_rows,
    _decision_rows,
    _game_instance_row,
    _scenario_row,
)

SENSITIVITY_TABLES = {
    "scenarios": "scenarios.csv",
    "game_instances": "game_instances.csv.gz",
    "decisions": "decisions.csv.gz",
    "beliefs_bu": "beliefs_bu.csv.gz",
}
CONDITION_ORDER = ("CI", "OL", "FB", "BU")
OBSERVATION_MODE_SEQUENCE_SSE = "baseline_sequence_sse"
OBSERVATION_MODE_INTERVAL_MEAN = "interval_mean"
OBSERVATION_MODES = {
    OBSERVATION_MODE_SEQUENCE_SSE,
    OBSERVATION_MODE_INTERVAL_MEAN,
}


def _deep_update(target: dict[str, Any], updates: Mapping[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _recompute_derived(config: dict[str, Any]) -> None:
    timing = config["timing"]
    wait = float(timing["waiting_horizon_s"])
    decision = float(timing["decision_interval_s"])
    count = round(wait / decision)
    if not math.isclose(count * decision, wait, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("Waiting horizon must be an integer multiple of decision interval")
    timing["executable_decision_epochs"] = list(range(count))
    timing["terminal_belief_epoch"] = count
    timing["maximum_horizon_s"] = wait + float(timing["lateral_transition_s"]) + float(timing["post_merge_buffer_s"])
    config["belief"]["update_before_executable_epochs"] = list(range(1, count))
    config["belief"]["terminal_update_epoch"] = count
    config["solver"]["a2_lookahead_s"] = float(timing["lateral_transition_s"]) + float(timing["post_merge_buffer_s"])
    scenarios = int(config["experiment"]["scenario_count"])
    config["experiment"]["expected_run_count"] = scenarios * 3 * 9 * 4


def resolve_variant_config(
    baseline: Mapping[str, Any], variant: Mapping[str, Any], *, noise_seed: int
) -> dict[str, Any]:
    config = copy.deepcopy(dict(baseline))
    _deep_update(config, variant.get("config_overrides", {}))
    spec = variant["scenario_spec"]
    config["experiment"]["scenario_count"] = int(spec["count"])
    config["experiment"]["design_variant"] = variant["variant_id"]
    config["experiment"]["scenario_bank_id"] = spec["bank_id"]
    _recompute_derived(config)
    validate_config(config, Path(__file__).resolve().parents[2] / "config" / "config.schema.json")
    observation_noise = float(variant.get("observation_noise_std_mps2", 0.0))
    observation_mode = str(
        variant.get("observation_likelihood_mode", OBSERVATION_MODE_SEQUENCE_SSE)
    )
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"Unknown observation likelihood mode: {observation_mode}")
    if observation_noise > 0.0 and observation_mode != OBSERVATION_MODE_INTERVAL_MEAN:
        raise ValueError("Positive observation noise requires interval_mean mode")
    interval_mean = observation_mode == OBSERVATION_MODE_INTERVAL_MEAN
    config["_sensitivity_runtime"] = {
        "variant_id": variant["variant_id"],
        "noise_seed": int(noise_seed),
        "observation_noise_std_mps2": observation_noise,
        "observation_likelihood_mode": observation_mode,
        "observation_aggregation": (
            "non_overlapping_interval_effective_hv_acceleration_mean"
            if interval_mean
            else "non_overlapping_interval_effective_hv_acceleration_sequence"
        ),
        "observation_draws_per_interval": 1 if interval_mean else 0,
        "observation_noise_key_version": OBSERVATION_NOISE_KEY_VERSION,
        "deterministic_zero_sigma_draw": 0.0,
    }
    execution_overrides = variant.get("execution_model_overrides") or {}
    config["_sensitivity_runtime"]["execution_mismatch_type"] = (
        str(variant.get("semantic_label", variant["variant_id"]))
        if execution_overrides
        else "none"
    )
    config["_execution_model_active"] = bool(execution_overrides)
    if execution_overrides:
        config["_execution_config"] = build_execution_config(config, execution_overrides)
    return config


def public_resolved_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(dict(config))
    value.pop("_execution_config", None)
    value.pop("_execution_model_active", None)
    value["sensitivity_runtime"] = value.pop("_sensitivity_runtime", {})
    return value


def _scenario_from_values(*, unit: Sequence[float], row_index: int, scenario_id: str,
                          config: Mapping[str, Any], v_a0: float,
                          closing0: float, margin0: float) -> Scenario:
    model = config["model"]
    v_h0 = v_a0 + closing0
    required0 = float(model["standstill_spacing_m"]) + float(model["rear_time_headway_s"]) * v_h0
    gap0 = margin0 + required0
    x_h0 = float(model["initial_hv_position_m"])
    vehicle_length = float(model["vehicle_length_m"])
    x_a0 = x_h0 + gap0 + vehicle_length
    return Scenario(
        scenario_id=scenario_id, scenario_bank_id=config["experiment"]["scenario_bank_id"],
        design_variant=config["experiment"]["design_variant"], master_seed=int(config["master_seed"]),
        lhs_row_index=int(row_index), lhs_unit=tuple(float(x) for x in unit),
        v_a0=float(v_a0), closing_speed0=float(closing0), margin0=float(margin0),
        v_h0=float(v_h0), required_gap0=float(required0), gap0=float(gap0),
        x_h0=float(x_h0), x_a0=float(x_a0), vehicle_length=float(vehicle_length),
    )


def _scenario_from_unit(*, unit: Sequence[float], row_index: int, scenario_id: str,
                        config: Mapping[str, Any], bounds: Mapping[str, Sequence[float]]) -> Scenario:
    order = config["lhs"]["dimension_order"]
    scaled = [float(bounds[name][0]) + float(unit[i]) * (float(bounds[name][1]) - float(bounds[name][0])) for i, name in enumerate(order)]
    return _scenario_from_values(
        unit=unit, row_index=row_index, scenario_id=scenario_id, config=config,
        v_a0=scaled[0], closing0=scaled[1], margin0=scaled[2],
    )


def _scenario_from_baseline_row(row: Any, config: Mapping[str, Any]) -> Scenario:
    return Scenario(
        scenario_id=str(row.scenario_id),
        scenario_bank_id=config["experiment"]["scenario_bank_id"],
        design_variant=config["experiment"]["design_variant"],
        master_seed=int(row.master_seed),
        lhs_row_index=int(row.lhs_row_index),
        lhs_unit=(float(row.lhs_u_v_a), float(row.lhs_u_closing_speed), float(row.lhs_u_safety_margin)),
        v_a0=float(row.v_a_initial_mps),
        closing_speed0=float(row.closing_speed_initial_mps),
        margin0=float(row.safety_margin_initial_m),
        v_h0=float(row.v_h_initial_mps),
        required_gap0=float(row.required_gap_initial_m),
        gap0=float(row.rear_gap_initial_m),
        x_h0=float(row.x_h_initial_m),
        x_a0=float(row.x_a_initial_m),
        vehicle_length=float(row.vehicle_length_m),
    )


def _scenario_from_remapped_baseline_row(row: Any, config: Mapping[str, Any],
                                           bounds: Mapping[str, Sequence[float]]) -> Scenario:
    closing_bounds = bounds["closing_speed_initial_mps"]
    margin_bounds = bounds["safety_margin_initial_m"]
    closing0 = float(closing_bounds[0]) + float(row.lhs_u_closing_speed) * (float(closing_bounds[1]) - float(closing_bounds[0]))
    margin0 = float(margin_bounds[0]) + float(row.lhs_u_safety_margin) * (float(margin_bounds[1]) - float(margin_bounds[0]))
    return _scenario_from_values(
        unit=(float(row.lhs_u_v_a), float(row.lhs_u_closing_speed), float(row.lhs_u_safety_margin)),
        row_index=int(row.lhs_row_index), scenario_id=str(row.scenario_id), config=config,
        v_a0=float(row.v_a_initial_mps), closing0=closing0, margin0=margin0,
    )


def _farthest_point_subset(unit: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or count > len(unit):
        raise ValueError("Invalid coverage-subset size")
    centre = np.full(unit.shape[1], 0.5)
    first = int(np.argmin(np.sum((unit-centre)**2, axis=1)))
    selected=[first]; minimum=np.sum((unit-unit[first])**2,axis=1); minimum[first]=-1
    while len(selected)<count:
        idx=int(np.argmax(minimum)); selected.append(idx)
        minimum=np.minimum(minimum,np.sum((unit-unit[idx])**2,axis=1)); minimum[selected]=-1
    return np.array(sorted(selected),dtype=int)


def build_scenarios(*, project_root: Path, config: Mapping[str, Any], variant: Mapping[str, Any]) -> list[Scenario]:
    baseline=pd.read_csv(Path(project_root)/"data"/"baseline"/"scenarios.csv")
    cols=["lhs_u_v_a","lhs_u_closing_speed","lhs_u_safety_margin"]
    unit=baseline[cols].to_numpy(float)
    spec=variant["scenario_spec"]; mode=spec["mode"]
    bounds=spec.get("bounds",config["lhs"]["bounds"])
    scenarios=[]
    if mode=="baseline_units":
        scenarios=[_scenario_from_baseline_row(row,config) for row in baseline.itertuples(index=False)]
    elif mode=="remap_baseline_units":
        scenarios=[_scenario_from_remapped_baseline_row(row,config,bounds) for row in baseline.itertuples(index=False)]
    elif mode=="coverage_subset":
        selected=_farthest_point_subset(unit,int(spec["count"]))
        scenarios=[_scenario_from_baseline_row(baseline.iloc[i],config) for i in selected]
    elif mode=="augment_baseline":
        scenarios=[_scenario_from_baseline_row(row,config) for row in baseline.itertuples(index=False)]
        extra=int(spec["count"])-len(scenarios)
        sampler=qmc.LatinHypercube(d=3,scramble=True,strength=1,optimization=None,rng=np.random.default_rng(int(spec["augmentation_seed"])))
        for offset,u in enumerate(sampler.random(n=extra),start=1):
            number=len(baseline)+offset
            scenarios.append(_scenario_from_unit(unit=u,row_index=number-1,scenario_id=f"SCN{number:04d}",config=config,bounds=bounds))
    else: raise ValueError(f"Unsupported scenario mode: {mode}")
    if len(scenarios)!=int(spec["count"]): raise RuntimeError("Unexpected scenario count")
    return scenarios


class SensitivityWriters:
    def __init__(self, output_directory: Path, config: Mapping[str, Any], variant_id: str, execution_seed: int):
        self.output_directory=Path(output_directory); self.config=config; self.variant_id=variant_id; self.execution_seed=int(execution_seed)
        self.streams={}; self.statistics={}
    def __enter__(self):
        prefix=("variant_id","execution_seed"); specs=self.config["output_tables"]
        defs={
            "scenarios":(prefix+tuple(specs["scenarios"]["columns"]),"none"),
            "game_instances":(prefix+tuple(specs["game_instances"]["columns"]),"gzip"),
            "decisions":(prefix+tuple(specs["decisions"]["columns"]),"gzip"),
            "beliefs_bu":(prefix+tuple(specs["beliefs"]["columns"]),"gzip"),
        }
        serialization=copy.deepcopy(self.config["serialization"]); serialization["gzip"]["compresslevel"]=1; serialization["gzip"]["original_filename"]=""
        for name,(columns,compression) in defs.items():
            stream=_CanonicalCsvStream(self.output_directory/SENSITIVITY_TABLES[name],columns,compression,serialization); stream.open(); self.streams[name]=stream
        return self
    def __exit__(self,exc_type,exc,tb):
        if exc_type is not None:
            for stream in self.streams.values(): stream.abort()
            return False
        for name,stream in self.streams.items(): self.statistics[name]=stream.close()
        return False
    def _prefix(self,row): return {"variant_id":self.variant_id,"execution_seed":self.execution_seed,**row}
    def write_scenario(self,scenario): self.streams["scenarios"].write(self._prefix(_scenario_row(scenario)))
    def write_trace(self,trace):
        self.streams["game_instances"].write(self._prefix(_game_instance_row(trace,self.config)))
        for row in _decision_rows(trace,self.config): self.streams["decisions"].write(self._prefix(row))
        if trace.key.information_condition=="BU":
            for row in _belief_rows(trace,self.config): self.streams["beliefs_bu"].write(self._prefix(row))


def _read_reference(project_root: Path, reference: Any, table: str) -> pd.DataFrame:
    if reference in (None,"baseline"):
        name={"game_instances":"game_instances.csv","decisions":"decisions.csv"}[table]
        return pd.read_csv(project_root/"data"/"baseline"/name,low_memory=False)
    if not isinstance(reference,Mapping): raise ValueError("Invalid reuse reference")
    directory=project_root/"data"/"sensitivity"/reference["variant_id"]/f"seed_{int(reference['execution_seed']):04d}"
    complete=directory/"complete.json"
    for _ in range(7200):
        if complete.exists(): break
        sleep(1)
    if not complete.exists(): raise TimeoutError(f"Reuse reference did not complete: {reference}")
    return pd.read_csv(directory/SENSITIVITY_TABLES[table],low_memory=False)


def _write_atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _write_frame(frame: pd.DataFrame, path: Path, columns: Sequence[str], sort_by: Sequence[str], float_format: str="%.12g") -> TableStatistics:
    frame=frame.loc[:,list(columns)].sort_values(list(sort_by),kind="mergesort",na_position="last")
    tmp=path.with_name(path.name+".merge.tmp")
    if path.suffix==".gz":
        with tmp.open("wb") as raw:
            with gzip.GzipFile(filename="",mode="wb",fileobj=raw,compresslevel=1,mtime=0) as gz:
                text=frame.to_csv(index=False,na_rep="",float_format=float_format,lineterminator="\n")
                gz.write(text.encode("utf-8"))
    else:
        frame.to_csv(tmp,index=False,na_rep="",float_format=float_format,lineterminator="\n")
    os.replace(tmp,path)
    content=hashlib.sha256()
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): content.update(chunk)
    return TableStatistics(path.name,len(frame),path.stat().st_size,content.hexdigest(),sha256_file(path))


def _merge_reused_conditions(*, project_root: Path, output_directory: Path, config: Mapping[str, Any],
                             variant_id: str, execution_seed: int, simulated_conditions: Sequence[str], reuse_reference: Any) -> dict[str,TableStatistics]:
    reused=[c for c in CONDITION_ORDER if c not in simulated_conditions]
    if not reused: return {}
    stats={}
    for table in ("game_instances","decisions"):
        path=output_directory/SENSITIVITY_TABLES[table]
        simulated=pd.read_csv(path,low_memory=False)
        ref=_read_reference(project_root,reuse_reference,table)
        if "variant_id" in ref.columns:
            ref=ref.drop(columns=[c for c in ("variant_id","execution_seed") if c in ref.columns])
        ref=ref[ref["information_condition"].isin(reused)].copy()
        if "scenario_id" in simulated.columns and "scenario_id" in ref.columns:
            ref = ref[ref["scenario_id"].isin(set(simulated["scenario_id"].astype(str)))].copy()
        ref.insert(0,"execution_seed",int(execution_seed)); ref.insert(0,"variant_id",variant_id)
        combined=pd.concat([simulated,ref],ignore_index=True,sort=False)
        columns=("variant_id","execution_seed",*config["output_tables"]["game_instances" if table=="game_instances" else "decisions"]["columns"])
        sort_by=("scenario_id","av_profile","true_latent_state_id","information_condition") if table=="game_instances" else ("run_id","decision_epoch")
        stats[table]=_write_frame(combined,path,columns,sort_by)
    return stats


def execute_variant(*, project_root: Path, variant: Mapping[str, Any], noise_seed: int, overwrite: bool=False) -> dict[str,Any]:
    project_root=Path(project_root)
    output=project_root/"data"/"sensitivity"/variant["variant_id"]/f"seed_{int(noise_seed):04d}"
    complete=output/"complete.json"
    if complete.exists() and not overwrite: return json.loads(complete.read_text())
    if overwrite and output.exists(): shutil.rmtree(output)
    output.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((project_root/"config"/"frozen_config.json").read_text())
    config=resolve_variant_config(baseline,variant,noise_seed=int(noise_seed))
    scenarios=build_scenarios(project_root=project_root,config=config,variant=variant)
    states=latent_states_from_config(config)
    expected=len(scenarios)*3*9*4
    conditions=tuple(variant.get("simulate_conditions",CONDITION_ORDER))
    if "BU" not in conditions: raise ValueError("Every execution must recompute BU")
    simulated_expected=len(scenarios)*3*9*len(conditions)
    started=perf_counter(); run_count=0; decision_count=0
    with SensitivityWriters(output,config,variant["variant_id"],int(noise_seed)) as writers:
        for scenario in scenarios:
            writers.write_scenario(scenario)
            for av_profile in config["experiment"]["av_profile_order"]:
                traces=run_scenario_profile_block(scenario=scenario,av_profile=av_profile,true_latent_states=states,config=config,conditions=conditions)
                for trace in traces:
                    writers.write_trace(trace); run_count+=1; decision_count+=len(trace.decisions)
    if run_count!=simulated_expected: raise RuntimeError(f"Expected {simulated_expected} simulated runs, observed {run_count}")
    reused_stats=_merge_reused_conditions(project_root=project_root,output_directory=output,config=config,variant_id=variant["variant_id"],execution_seed=int(noise_seed),simulated_conditions=conditions,reuse_reference=variant.get("reuse_reference","baseline"))
    writers.statistics.update(reused_stats)
    games=pd.read_csv(output/SENSITIVITY_TABLES["game_instances"],low_memory=False)
    decisions=pd.read_csv(output/SENSITIVITY_TABLES["decisions"],low_memory=False)
    if len(games)!=expected: raise RuntimeError(f"Expected {expected} archived runs, observed {len(games)}")
    elapsed=perf_counter()-started
    resolved=output/"resolved_config.json"; resolved.write_bytes(canonical_json_bytes(public_resolved_config(config)))
    metadata={
        "status":"PASS","variant_id":variant["variant_id"],"execution_seed":int(noise_seed),
        "scenario_count":len(scenarios),"run_count":expected,"simulated_run_count":run_count,
        "reused_run_count":expected-run_count,"simulated_conditions":list(conditions),
        "reused_conditions":[c for c in CONDITION_ORDER if c not in conditions],
        "reuse_reference":variant.get("reuse_reference","baseline"),"decision_count":int(len(decisions)),
        "expected_run_count":expected,
        "condition_counts":dict(sorted(Counter(games["information_condition"].astype(str)).items())),
        "final_action_counts":dict(sorted(Counter(games["final_av_action"].astype(str)).items())),
        "elapsed_seconds":elapsed,"runs_per_second":expected/elapsed if elapsed else None,
        "simulated_runs_per_second":run_count/elapsed if elapsed else None,
        "completed_utc":datetime.now(timezone.utc).isoformat(),"resolved_config_sha256":sha256_file(resolved),
        "tables":{name:asdict(value) for name,value in writers.statistics.items()},
    }
    _write_atomic_json(complete, metadata)
    return metadata


def load_registry(path: Path) -> dict[str,Any]:
    path=Path(path); registry=json.loads(path.read_text())
    schema_path=path.with_name("sensitivity_registry.schema.json")
    if schema_path.exists(): jsonschema.Draft202012Validator(json.loads(schema_path.read_text())).validate(registry)
    ids=[x["variant_id"] for x in registry["variants"]]
    if len(ids)!=len(set(ids)): raise ValueError("Duplicate variant IDs")
    return registry


def execution_plan(registry: Mapping[str,Any]):
    return [(dict(v),int(seed)) for v in registry["variants"] for seed in v["execution_seeds"]]
