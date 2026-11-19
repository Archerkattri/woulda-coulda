"""The behaviour-aware logging pilot must be internally consistent.

The pilot's claim is an order-of-magnitude statement about ESS, so the tests
pin the machinery rather than the numbers: the mixture's probabilities are the
member average, sampling follows those probabilities, ESS is scale invariant,
the diagonal is 1 by construction, and the committed markdown is exactly what
the renderer produces from the JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_behavior_logging_pilot as pilot  # noqa: E402
from woulda_coulda.policy_bank import (  # noqa: E402
    AGENT_CELL,
    EMPTY,
    GOAL,
    N_ACTIONS,
    policy_bank,
)

JSON_PATH = ROOT / "reports" / "fourrooms-behaviour-logging-pilot.json"
MD_PATH = ROOT / "reports" / "fourrooms-behaviour-logging-pilot.md"


def sample_image() -> np.ndarray:
    """A valid empty 7x7 view with one visible goal."""
    image = np.full((7, 7, 3), EMPTY, dtype=np.uint8)
    image[..., 1] = 0
    image[..., 2] = 0
    image[3, 2] = (GOAL, 0, 0)
    image[AGENT_CELL] = (EMPTY, 0, 0)
    return image


def mixture():
    bank = policy_bank()
    names = list(bank)
    return pilot.BankMixture(
        [bank[n] for n in names], np.full(len(names), 1.0 / len(names)))


def test_mixture_probabilities_are_the_member_average():
    image = sample_image()
    bank = policy_bank()
    expected = np.mean([p.action_probs(image) for p in bank.values()], axis=0)
    got = mixture().action_probs(image)
    assert got.shape == (N_ACTIONS,)
    assert np.isclose(got.sum(), 1.0)
    assert np.allclose(got, expected)


def test_mixture_sampling_matches_its_probabilities():
    image = sample_image()
    policy = mixture()
    probs = policy.action_probs(image)
    rng = np.random.default_rng(20261118)
    draws = np.array([policy.sample(image, rng) for _ in range(20_000)])
    empirical = np.bincount(draws, minlength=N_ACTIONS) / len(draws)
    assert np.max(np.abs(empirical - probs)) < 0.01


def test_ess_is_scale_invariant_and_bounded():
    equal = np.zeros(100)
    assert pilot.ess_from_logw(equal) == 100.0
    assert pilot.ess_from_logw(equal + 1234.0) == 100.0
    dominant = np.full(100, -1000.0)
    dominant[0] = 0.0
    assert pilot.ess_from_logw(dominant) < 1.000001
    assert pilot.ess_from_logw(dominant) > 0.999999


def test_log_weights_are_zero_on_the_diagonal():
    image = sample_image()
    key = pilot.image_key(image)
    index = {key: 0}
    policy = policy_bank()["goal_seek"]
    probs = np.stack([policy.action_probs(image)])
    actions = np.array([policy.base_action(image), 0, 1, 2, 3, 4, 5, 6])
    keys = [[key] * len(actions)]
    lengths = np.array([len(actions)])
    logw = pilot.log_weights(
        keys, [actions], lengths, index, probs, probs)
    assert np.allclose(logw, 0.0)


def test_committed_pilot_artifact_is_consistent():
    if not JSON_PATH.exists():
        import pytest

        pytest.skip("no pilot artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    names = summary["bank"]["names"]
    matrix = summary["matrix"]

    for name in names:
        assert abs(matrix[name][name]["ess_fraction"] - 1.0) < 1e-9
    assert "bank_mixture" in matrix

    bank_off = [
        (a, b, matrix[a][b]["ess_fraction"])
        for a in names for b in names if a != b
    ]
    above = [(a, b) for a, b, value in bank_off if value >= 0.10]
    recorded = {
        (cell["logger"], cell["target"])
        for cell in summary["bank_off_diagonal_above_10pct"]
    }
    assert recorded == set(above)

    assert summary["mixture_best_bank_target"]["target"] in names
    assert (
        summary["mixture_best_bank_target"]["ess_fraction"]
        == matrix["bank_mixture"][summary["mixture_best_bank_target"]["target"]]["ess_fraction"]
    )
    assert MD_PATH.read_text(encoding="utf-8") == pilot.render(summary)
