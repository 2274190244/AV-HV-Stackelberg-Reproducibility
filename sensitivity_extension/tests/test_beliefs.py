from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from av_hv_sim.beliefs import (
    belief_entropy,
    initial_belief,
    log_likelihoods,
    modal_hv_response,
    point_mass_belief,
    update_belief,
)
from av_hv_sim.config import load_config
from av_hv_sim.policies import HvAction


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "config" / "config.json")


def test_neutral_prior_order_and_mass(config):
    belief = initial_belief(config)
    assert belief.state_order == tuple(config["belief"]["state_order"])
    probabilities = belief.as_dict()
    assert len(probabilities) == 9
    assert probabilities["moderate__1.25"] == pytest.approx(0.60)
    assert math.fsum(probabilities.values()) == pytest.approx(1.0)


def test_complete_information_belief_is_point_mass(config):
    belief = point_mass_belief("aggressive__1.50", config)
    assert belief.probability("aggressive__1.50") == pytest.approx(1.0)
    assert sum(probability > 0.0 for probability in belief.probabilities) == 1
    assert belief_entropy(belief) == pytest.approx(0.0)


def test_update_uses_logsumexp_and_normalises(config):
    prior = initial_belief(config)
    predictions = {
        state_id: ([0.0, 0.0] if state_id != "cautious__0.75" else [-2.0, -2.0])
        for state_id in prior.state_order
    }
    posterior, log_likelihood = update_belief(
        prior=prior,
        observed=[-2.0, -2.0],
        predicted_by_state=predictions,
        config=config,
        epoch=1,
    )
    assert posterior.epoch == 1
    assert all(probability >= 0.0 for probability in posterior.probabilities)
    assert math.fsum(posterior.probabilities) == pytest.approx(1.0)
    assert all(math.isfinite(value) for value in log_likelihood.values())
    assert posterior.probability("cautious__0.75") > prior.probability("cautious__0.75")


def test_identical_predictions_receive_identical_likelihoods(config):
    state_ids = config["belief"]["state_order"]
    predictions = {state_id: [0.0, 1.0, 0.0] for state_id in state_ids}
    likelihoods = log_likelihoods(
        observed=[0.2, 0.8, 0.1],
        predicted_by_state=predictions,
        state_order=state_ids,
        likelihood_scale=0.5,
    )
    assert len(set(likelihoods.values())) == 1


def test_modal_response_aggregates_posterior_mass_by_response(config):
    prior = initial_belief(config)
    probabilities = {state_id: 0.0 for state_id in prior.state_order}
    probabilities["cautious__0.75"] = 0.35
    probabilities["cautious__1.25"] = 0.25
    probabilities["aggressive__1.50"] = 0.40
    belief = prior.with_probabilities(probabilities, epoch=2)
    responses = {state_id: HvAction.MAINTAIN for state_id in prior.state_order}
    responses["cautious__0.75"] = HvAction.YIELD
    responses["cautious__1.25"] = HvAction.YIELD
    responses["aggressive__1.50"] = HvAction.BLOCK
    assert modal_hv_response(belief, responses, config) is HvAction.YIELD


def test_modal_response_tie_uses_h1_h2_h3_order(config):
    prior = initial_belief(config)
    probabilities = {state_id: 0.0 for state_id in prior.state_order}
    probabilities["cautious__0.75"] = 0.5
    probabilities["aggressive__1.50"] = 0.5
    belief = prior.with_probabilities(probabilities, epoch=1)
    responses = {state_id: HvAction.MAINTAIN for state_id in prior.state_order}
    responses["cautious__0.75"] = HvAction.YIELD
    responses["aggressive__1.50"] = HvAction.BLOCK
    assert modal_hv_response(belief, responses, config) is HvAction.YIELD


def test_uniform_entropy_is_log_nine(config):
    prior = initial_belief(config)
    uniform = prior.with_probabilities(
        {state_id: 1.0 / 9.0 for state_id in prior.state_order}, epoch=0
    )
    assert belief_entropy(uniform) == pytest.approx(math.log(9.0))


def test_invalid_prior_support_is_rejected(config):
    value = copy.deepcopy(config)
    value["belief"]["prior_probabilities"][0] = 0.0
    value["belief"]["prior_probabilities"][1] += 0.05
    with pytest.raises(ValueError, match="strictly positive"):
        initial_belief(value)


def test_likelihood_is_gaussian_sse_over_supplied_sequence(config):
    """Deterministic path: SSE over the full integration-sample sequence."""
    state_ids = config["belief"]["state_order"]
    predictions = {state_id: [0.0, 2.0] for state_id in state_ids}
    predictions[state_ids[0]] = [0.0, 3.0]
    likelihoods = log_likelihoods(
        observed=[0.0, 2.0],
        predicted_by_state=predictions,
        state_order=state_ids,
        likelihood_scale=0.5,
    )
    # state[0]: (0-0)^2 + (2-3)^2 = 1 -> -0.5/0.25 * 1 = -2.0 ; others 0.0
    assert likelihoods[state_ids[0]] == pytest.approx(-2.0)
    for state_id in state_ids[1:]:
        assert likelihoods[state_id] == pytest.approx(0.0)


def test_likelihood_of_collapsed_interval_mean_is_single_scalar(config):
    """Noise path: a collapsed single interval-mean gives one squared residual."""
    state_ids = config["belief"]["state_order"]
    predictions = {state_id: [1.0] for state_id in state_ids}
    predictions[state_ids[0]] = [2.0]
    likelihoods = log_likelihoods(
        observed=[1.0],
        predicted_by_state=predictions,
        state_order=state_ids,
        likelihood_scale=0.5,
    )
    assert likelihoods[state_ids[0]] == pytest.approx(-2.0)
    for state_id in state_ids[1:]:
        assert likelihoods[state_id] == pytest.approx(0.0)


def test_interval_mean_collapse_is_grid_invariant(config):
    """Collapsing to one interval mean makes evidence independent of grid density."""
    state_ids = config["belief"]["state_order"]

    def collapsed(observed, predicted):
        observed_mean = math.fsum(observed) / len(observed)
        return log_likelihoods(
            observed=[observed_mean],
            predicted_by_state={
                state_id: [math.fsum(values) / len(values)]
                for state_id, values in predicted.items()
            },
            state_order=state_ids,
            likelihood_scale=0.5,
        )

    coarse = collapsed([0.0, 2.0], {sid: [0.5, 1.5] for sid in state_ids})
    fine = collapsed([0.0, 0.0, 2.0, 2.0], {sid: [0.5, 0.5, 1.5, 1.5] for sid in state_ids})
    assert coarse == fine


def test_likelihood_rejects_mismatched_sequence_lengths(config):
    state_ids = config["belief"]["state_order"]
    predictions = {state_id: [0.0, 2.0] for state_id in state_ids}
    predictions[state_ids[0]] = [1.0]
    with pytest.raises(ValueError, match="equal length"):
        log_likelihoods(
            observed=[0.0, 2.0],
            predicted_by_state=predictions,
            state_order=state_ids,
            likelihood_scale=0.5,
        )


def test_empty_observation_interval_is_rejected(config):
    state_ids = config["belief"]["state_order"]
    with pytest.raises(ValueError, match="at least one"):
        log_likelihoods(
            observed=[],
            predicted_by_state={state_id: [] for state_id in state_ids},
            state_order=state_ids,
            likelihood_scale=0.5,
        )
