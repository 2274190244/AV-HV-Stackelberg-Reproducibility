"""Discrete latent-state beliefs and unilateral Bayesian updating."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from scipy.special import logsumexp

from .policies import HvAction


@dataclass(frozen=True, slots=True)
class BeliefState:
    state_order: tuple[str, ...]
    probabilities: tuple[float, ...]
    epoch: int

    def __post_init__(self) -> None:
        if len(self.state_order) != len(self.probabilities):
            raise ValueError("Belief state and probability lengths differ")
        if len(set(self.state_order)) != len(self.state_order):
            raise ValueError("Belief state identifiers must be unique")
        if any(
            not math.isfinite(probability) or probability < 0.0
            for probability in self.probabilities
        ):
            raise ValueError("Belief probabilities must be finite and non-negative")
        if not math.isclose(
            math.fsum(self.probabilities), 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("Belief probabilities must sum to one")

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.state_order, self.probabilities, strict=True))

    def probability(self, state_id: str) -> float:
        try:
            index = self.state_order.index(state_id)
        except ValueError as exc:
            raise KeyError(state_id) from exc
        return self.probabilities[index]

    def with_probabilities(
        self,
        probabilities: Mapping[str, float],
        *,
        epoch: int,
    ) -> "BeliefState":
        if set(probabilities) != set(self.state_order):
            raise ValueError("Replacement belief must contain exactly the declared states")
        return BeliefState(
            state_order=self.state_order,
            probabilities=tuple(float(probabilities[state_id]) for state_id in self.state_order),
            epoch=epoch,
        )


@dataclass(frozen=True, slots=True)
class BeliefObservationAudit:
    interval_start: float
    interval_end: float
    true_interval_mean: float
    predicted_interval_accelerations: Mapping[str, float]
    observed_interval_acceleration: float
    noise_draw: float
    sigma: float
    mismatch_type: str


@dataclass(frozen=True, slots=True)
class BeliefRecord:
    epoch: int
    prior: BeliefState
    log_likelihoods: Mapping[str, float] | None
    posterior: BeliefState
    update_opportunity: bool
    terminal_only: bool
    observation_audit: BeliefObservationAudit | None = None


def initial_belief(config: Mapping[str, Any]) -> BeliefState:
    order = tuple(config["belief"]["state_order"])
    probabilities = tuple(
        float(probability) for probability in config["belief"]["prior_probabilities"]
    )
    if any(probability <= 0.0 for probability in probabilities):
        raise ValueError("The configured prior must assign strictly positive support to every state")
    return BeliefState(state_order=order, probabilities=probabilities, epoch=0)


def point_mass_belief(true_state_id: str, config: Mapping[str, Any]) -> BeliefState:
    order = tuple(config["belief"]["state_order"])
    if true_state_id not in order:
        raise ValueError(f"Unknown true latent state: {true_state_id}")
    probabilities = tuple(1.0 if state_id == true_state_id else 0.0 for state_id in order)
    return BeliefState(state_order=order, probabilities=probabilities, epoch=0)


def log_likelihoods(
    *,
    observed: Sequence[float],
    predicted_by_state: Mapping[str, Sequence[float]],
    state_order: Sequence[str],
    likelihood_scale: float,
) -> dict[str, float]:
    """Calculate current Equation (6a) in log space for one disjoint interval."""

    if not math.isfinite(likelihood_scale) or likelihood_scale <= 0.0:
        raise ValueError("Likelihood scale must be positive and finite")
    observed_values = tuple(float(value) for value in observed)
    if not observed_values:
        raise ValueError("A belief update requires at least one observation")
    if not all(math.isfinite(value) for value in observed_values):
        raise ValueError("Observed accelerations must be finite")
    if set(predicted_by_state) != set(state_order):
        raise ValueError("Predictions must contain exactly the declared latent states")

    # The likelihood is the Gaussian SSE over whatever sequence the caller
    # supplies. Deterministic executions pass the full integration-sample
    # sequence (matching the frozen baseline); observation-noise executions pass
    # a single interval-mean scalar, which reduces the SSE to one squared term.
    coefficient = -0.5 / (likelihood_scale * likelihood_scale)
    result: dict[str, float] = {}
    for state_id in state_order:
        predicted = tuple(float(value) for value in predicted_by_state[state_id])
        if len(predicted) != len(observed_values):
            raise ValueError("Observed and predicted sequences must have equal length")
        if not all(math.isfinite(value) for value in predicted):
            raise ValueError("Predicted accelerations must be finite")
        squared_error = math.fsum(
            (actual - expected) ** 2
            for actual, expected in zip(observed_values, predicted, strict=True)
        )
        result[state_id] = coefficient * squared_error
    return result


def update_belief(
    *,
    prior: BeliefState,
    observed: Sequence[float],
    predicted_by_state: Mapping[str, Sequence[float]],
    config: Mapping[str, Any],
    epoch: int,
) -> tuple[BeliefState, dict[str, float]]:
    """Apply current Equation (6b) using log-sum-exp normalisation."""

    log_likelihood = log_likelihoods(
        observed=observed,
        predicted_by_state=predicted_by_state,
        state_order=prior.state_order,
        likelihood_scale=float(config["belief"]["likelihood_scale_mps2"]),
    )
    log_unnormalised = []
    for state_id, probability in zip(
        prior.state_order, prior.probabilities, strict=True
    ):
        log_prior = -math.inf if probability == 0.0 else math.log(probability)
        log_unnormalised.append(log_prior + log_likelihood[state_id])
    normaliser = float(logsumexp(log_unnormalised))
    if not math.isfinite(normaliser):
        raise ValueError("Belief update has no finite posterior support")
    probabilities = tuple(
        math.exp(value - normaliser) for value in log_unnormalised
    )
    posterior = BeliefState(
        state_order=prior.state_order,
        probabilities=probabilities,
        epoch=epoch,
    )
    return posterior, log_likelihood


def belief_entropy(belief: BeliefState) -> float:
    return -math.fsum(
        probability * math.log(probability)
        for probability in belief.probabilities
        if probability > 0.0
    )


def modal_hv_response(
    belief: BeliefState,
    state_responses: Mapping[str, HvAction],
    config: Mapping[str, Any],
) -> HvAction:
    """Aggregate posterior mass by predicted response and apply the fixed tie order."""

    missing = [
        state_id
        for state_id, probability in belief.as_dict().items()
        if probability > 0.0 and state_id not in state_responses
    ]
    if missing:
        raise ValueError(f"Missing predicted responses for states: {missing}")
    mass = {action: 0.0 for action in HvAction}
    for state_id, probability in belief.as_dict().items():
        if probability > 0.0:
            mass[state_responses[state_id]] += probability
    maximum = max(mass.values())
    tolerance = float(config["solver"]["utility_tie_tolerance"])
    tied = {
        action for action, probability in mass.items() if abs(probability - maximum) <= tolerance
    }
    action_by_code = {action.value: action for action in HvAction}
    for code in config["belief"]["modal_response_tie_order"]:
        action = action_by_code[code]
        if action in tied:
            return action
    raise RuntimeError("Modal-response tie order did not cover all HV actions")
