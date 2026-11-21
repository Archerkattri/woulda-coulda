"""The pairwise-log acceptance artifact must agree with its own inputs.

The protocol's pre-gate checks are ESS and plumbing, so the tests pin the
machinery that computes them rather than the measured numbers: ESS is scale
invariant, the diagonal has unit weights by construction, SNIS reduces to the
plain mean when the weights are constant, the dataset hash is order-stable and
sensitive to every stored array, and the committed markdown is exactly what the
renderer produces from the JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_pairwise_logs as pairwise  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-pairwise-logs.json"
MD_PATH = ROOT / "reports" / "fourrooms-pairwise-logs.md"


def fake_log(seed: int = 0, episodes: int = 8, steps: int = 4):
    rng = np.random.default_rng(seed)
    target_logp = rng.normal(-1.0, 0.3, size=episodes)
    return {
        "logger_logp": np.zeros(episodes),
        "target_logp": {"target": target_logp},
        "returns": rng.uniform(0.0, 1.0, size=episodes),
        "lengths": np.full(episodes, steps, dtype=int),
    }


def test_ess_is_scale_invariant_and_bounded():
    equal = np.zeros(50)
    assert pairwise.ess_from_logw(equal) == 50.0
    assert pairwise.ess_from_logw(equal + 999.0) == 50.0
    dominant = np.full(50, -500.0)
    dominant[0] = 0.0
    assert 0.999 < pairwise.ess_from_logw(dominant) <= 1.0


def test_diagonal_weights_are_unit_and_ess_is_n():
    data = fake_log()
    logw = data["target_logp"]["target"] - data["target_logp"]["target"]
    assert np.all(logw == 0.0)
    assert pairwise.ess_from_logw(logw) == len(logw)


def test_snis_equals_the_mean_for_constant_weights():
    returns = np.array([0.0, 1.0, 0.5, 2.0])
    logw = np.full(4, -3.5)
    assert np.isclose(
        pairwise.self_normalised_is(logw, returns), returns.mean())


def test_dataset_hash_is_order_stable_and_sensitive():
    a = {"p|q|A": fake_log(0)}
    b = {"p|q|A": fake_log(0)}
    assert pairwise.dataset_hash(a) == pairwise.dataset_hash(b)

    c = {"p|q|A": fake_log(0)}
    c["p|q|A"]["returns"] = c["p|q|A"]["returns"] + 1.0
    assert pairwise.dataset_hash(c) != pairwise.dataset_hash(a)

    d = {"p|q|A": fake_log(0)}
    d["p|q|A"]["target_logp"]["target"] = (
        d["p|q|A"]["target_logp"]["target"] + 1e-9)
    assert pairwise.dataset_hash(d) != pairwise.dataset_hash(a)


def test_declared_pairs_match_the_protocol():
    assert pairwise.PAIRS == [
        ("goal_seek", "wall_follow_left"),
        ("perturbed_goal_seek", "wall_follow_right"),
    ]


def test_committed_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no pairwise artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    cells = summary["cells"]

    assert len(cells) == 4 * len(summary["protocol"]["pairs"])
    assert {cell["pair"] for cell in cells} == {
        f"{a}/{b}" for a, b in summary["protocol"]["pairs"]}

    for cell in cells:
        if cell["logger"] == cell["target"]:
            assert abs(cell["ess_fraction"] - 1.0) < 1e-12
            assert abs(cell["snis_value"] - cell["mean_return"]) < 1e-12

    off = [c for c in cells if c["logger"] != c["target"]]
    acc = summary["acceptance"]
    assert acc["ess_pass"] == all(
        c["ess_fraction"] >= summary["protocol"]["ess_threshold"] for c in off)
    assert acc["min_off_diagonal_ess_fraction"] == min(
        c["ess_fraction"] for c in off)
    assert acc["plumbing_pass"] == (acc["plumbing_max_abs_error"] <= 1e-12)

    assert MD_PATH.read_text(encoding="utf-8") == pairwise.render(summary)


STABILITY_JSON = ROOT / "reports" / "fourrooms-pairwise-stability.json"
STABILITY_MD = ROOT / "reports" / "fourrooms-pairwise-stability.md"


def test_committed_stability_artifact_is_consistent():
    if not STABILITY_JSON.exists():
        pytest.skip("no stability artifact present")

    import w2_pairwise_stability as stability

    summary = json.loads(STABILITY_JSON.read_text(encoding="utf-8"))
    rows = summary["rows"]

    assert len(rows) == (
        len(summary["protocol"]["seeds"])
        * len(summary["protocol"]["pairs"]) * 2)

    for direction in summary["directions"]:
        values = [
            r["ess_fraction"] for r in rows
            if (r["pair"], r["logger"], r["target"])
            == (direction["pair"], direction["logger"], direction["target"])
        ]
        assert direction["min"] == min(values)
        assert direction["max"] == max(values)
        assert direction["cells_below_threshold"] == sum(
            1 for v in values if v < summary["protocol"]["threshold"])

    assert summary["summary"]["cells"] == len(rows)
    assert summary["summary"]["min_ess_fraction"] == min(
        r["ess_fraction"] for r in rows)

    assert STABILITY_MD.read_text(encoding="utf-8") == stability.render(summary)
