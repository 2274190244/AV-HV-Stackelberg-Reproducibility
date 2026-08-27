"""Deterministic observation perturbations and planner--execution mismatch helpers."""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np


def build_execution_config(
    planner_config: Mapping[str, Any], overrides: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return an execution copy with only declared physical-command overrides."""
    result = copy.deepcopy(dict(planner_config))
    result.pop("_execution_config", None)
    if not overrides:
        return result
    allowed = {
        "hv_yield_acceleration_mps2",
        "hv_maintain_acceleration_mps2",
        "hv_block_acceleration_mps2",
    }
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unsupported execution-model overrides: {sorted(unknown)}")
    for key, value in overrides.items():
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Execution override {key} must be finite")
        result["model"][key] = value
    return result


def execution_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve the true execution model while leaving the planner model unchanged."""
    if not bool(config.get("_execution_model_active", False)):
        return config
    return config.get("_execution_config", config)


def _stable_uint64(parts: Sequence[object]) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


OBSERVATION_NOISE_KEY_VERSION = "interval-hv-mean-v1"


def observation_noise_key(
    *,
    config: Mapping[str, Any],
    scenario_id: str,
    av_profile: str,
    true_hv_profile: str,
    true_delay: float,
    observation_interval: int,
) -> tuple[object, ...]:
    """Return the worker-, row-, and filesystem-independent draw identity."""
    runtime = config.get("_sensitivity_runtime", {})
    return (
        OBSERVATION_NOISE_KEY_VERSION,
        runtime.get("variant_id", "baseline"),
        int(runtime.get("noise_seed", 0)),
        scenario_id,
        av_profile,
        true_hv_profile,
        format(float(true_delay), ".17g"),
        int(observation_interval),
    )


def interval_noise_scalar(
    *,
    config: Mapping[str, Any],
    scenario_id: str,
    av_profile: str,
    true_latent_state_id: str | None = None,
    observation_epoch: int | None = None,
    true_hv_profile: str | None = None,
    true_delay: float | None = None,
    observation_interval: int | None = None,
) -> float:
    runtime = config.get("_sensitivity_runtime", {})
    scale = float(runtime.get("observation_noise_std_mps2", 0.0))
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("Observation-noise scale must be finite and non-negative")
    if true_hv_profile is None or true_delay is None:
        if true_latent_state_id is None or "__" not in true_latent_state_id:
            raise ValueError("Observation-noise identity requires true HV profile and delay")
        true_hv_profile, delay_text = true_latent_state_id.rsplit("__", 1)
        true_delay = float(delay_text)
    interval = observation_interval if observation_interval is not None else observation_epoch
    if interval is None:
        raise ValueError("Observation-noise identity requires an observation interval")
    if scale == 0.0:
        return 0.0
    seed = _stable_uint64(
        observation_noise_key(
            config=config,
            scenario_id=scenario_id,
            av_profile=av_profile,
            true_hv_profile=true_hv_profile,
            true_delay=true_delay,
            observation_interval=interval,
        )
    )
    return float(np.random.default_rng(seed).normal(0.0, scale))


def perturb_interval_observation(
    observed: Sequence[float],
    *,
    config: Mapping[str, Any],
    scenario_id: str,
    av_profile: str,
    true_latent_state_id: str | None = None,
    observation_epoch: int | None = None,
    true_hv_profile: str | None = None,
    true_delay: float | None = None,
    observation_interval: int | None = None,
) -> tuple[float, ...]:
    """Aggregate a true interval once and add exactly one stable Gaussian draw."""
    values = tuple(float(value) for value in observed)
    if not values:
        return values
    true_mean = math.fsum(values) / len(values)
    noise = interval_noise_scalar(
        config=config,
        scenario_id=scenario_id,
        av_profile=av_profile,
        true_latent_state_id=true_latent_state_id,
        observation_epoch=observation_epoch,
        true_hv_profile=true_hv_profile,
        true_delay=true_delay,
        observation_interval=observation_interval,
    )
    return (true_mean + noise,)
