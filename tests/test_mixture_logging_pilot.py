"""The mixture-logging pilot: mixture arithmetic, selection rule, artifact.

Three properties are pinned: the mixture is the weighted average of the two
members, a component's step ratio cannot exceed 1/alpha, and the selection rule
is the predeclared one. The artifact test also enforces that the pilot is not
readable as a gate: no value estimate may appear in it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_mixture_logging_pilot as mp  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-mixture-logging-pilot.json"
MD_PATH = ROOT / "reports" / "fourrooms-mixture-logging-pilot.md"


class FixedPolicy:
    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=float)

    def action_probs(self, image):
        return self.probs


def test_pair_mixture_is_the_weighted_average():
    a = np.array([0.6, 0.3, 0.1])
    b = np.array([0.2, 0.2, 0.6])
    mu = mp.PairMixture("t", FixedPolicy(a), FixedPolicy(b), 0.25)
    got = mu.action_probs(None)
    assert np.allclose(got, 0.25 * a + 0.75 * b)
    assert abs(got.sum() - 1.0) < 1e-12


def test_component_step_ratio_is_bounded_by_one_over_alpha():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.dirichlet(np.ones(7))
        b = rng.dirichlet(np.ones(7))
        alpha = float(rng.uniform(0.05, 0.95))
        mu = mp.PairMixture("t", FixedPolicy(a), FixedPolicy(b), alpha).action_probs(None)
        ratio = np.divide(a, mu, out=np.zeros_like(a), where=mu > 0)
        assert ratio.max() <= 1.0 / alpha + 1e-12


def test_step_bound_is_per_alpha_and_takes_the_harder_side():
    # At alpha 0.8 the wall-following target's ceiling is 1/(1-alpha) = 5,
    # not the grid-wide 1/0.3 = 3.33 that a single bound would impose.
    assert abs(mp.step_bound(0.5) - 2.0) < 1e-12
    assert abs(mp.step_bound(0.8) - 5.0) < 1e-12
    assert abs(mp.step_bound(0.3) - 1.0 / 0.3) < 1e-12

    cells = [
        {"alpha": 0.8, "max_step_ratio": 4.8, "ess_fraction": 0.4,
         "success_rate": 0.3},
        {"alpha": 0.5, "max_step_ratio": 1.99, "ess_fraction": 0.3,
         "success_rate": 0.3},
    ]
    got = mp.checks_from_cells(cells)
    assert got["step_ratio_bound_holds"] is True
    assert got["min_step_bound_margin"] > 1.0

    cells[0]["max_step_ratio"] = 5.1
    assert mp.checks_from_cells(cells)["step_ratio_bound_holds"] is False


def test_selection_rule_picks_the_smallest_clearing_alpha():
    def cells(alpha, ess):
        return [{"alpha": alpha, "ess_fraction": e} for e in ess]

    grid = (cells(0.3, [0.5, 0.05]) + cells(0.5, [0.3, 0.2])
            + cells(0.7, [0.4, 0.4]))
    got = mp.select_alpha(grid, (0.3, 0.5, 0.7))
    assert got["selected_alpha"] == 0.5
    assert [r["clears"] for r in got["rows"]] == [False, True, True]

    no_clear = mp.select_alpha(cells(0.3, [0.5, 0.05]), (0.3,))
    assert no_clear["selected_alpha"] is None


def _walk_keys(node, prefix=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield f"{prefix}.{key}"
            yield from _walk_keys(value, f"{prefix}.{key}")
    elif isinstance(node, list):
        for item in node:
            yield from _walk_keys(item, prefix)


def test_committed_pilot_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no mixture pilot artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    proto = summary["protocol"]

    assert proto["status"].startswith("feasibility pilot")
    assert tuple(proto["alphas"]) == mp.ALPHAS
    assert proto["episodes_per_log"] == mp.EPISODES

    grid = summary["grid"]
    expected = len(proto["alphas"]) * len(proto["pairs"]) * 2
    assert len(grid) == expected
    assert {c["alpha"] for c in grid} == set(proto["alphas"])
    assert {c["seed"] for c in grid} == {proto["grid_seed"]}
    assert all(c["ess_fraction"] > 0.0 for c in grid)

    for c in grid + summary["confirmation"]:
        assert c["max_step_ratio"] <= mp.step_bound(c["alpha"]) + 1e-9
        assert 0.0 <= c["success_rate"] <= 1.0

    # Every reported check must be rederivable from the stored cells.
    # The selection must be exactly what the predeclared rule produces.
    recomputed = mp.select_alpha(grid, tuple(proto["alphas"]))
    assert summary["selection"]["selected_alpha"] == recomputed["selected_alpha"]
    assert summary["checks"] == mp.checks_from_cells(
        grid + summary["confirmation"], recomputed["selected_alpha"])

    if recomputed["selected_alpha"] is None:
        assert summary["confirmation"] == []
    else:
        assert {c["alpha"] for c in summary["confirmation"]} == {
            recomputed["selected_alpha"]}
        assert {c["seed"] for c in summary["confirmation"]} == set(
            proto["confirm_seeds"])

    assert MD_PATH.read_text(encoding="utf-8") == mp.render(summary)


def test_pilot_artifact_reports_no_value_estimate():
    """The pilot must stay a data-path artifact, not a gate result."""
    if not JSON_PATH.exists():
        pytest.skip("no mixture pilot artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    forbidden = ("snis", "value", "difference", "return", "oracle")
    keys = " ".join(k.rsplit(".", 1)[-1].lower() for k in _walk_keys(summary))
    for word in forbidden:
        assert word not in keys, f"pilot artifact exposes {word!r}"