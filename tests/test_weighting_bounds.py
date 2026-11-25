"""The weighting-bounds diagnostic: mixture arithmetic and the exact lambda range.

The script's only machinery is a weighted average of two cells per target plus
an exact inversion of the resulting linear difference. Both are pinned here,
and the artifact is checked against the artifacts it derives from.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_weighting_bounds as wb  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-weighting-bounds.json"
MD_PATH = ROOT / "reports" / "fourrooms-weighting-bounds.md"
DIAG_JSON = ROOT / "reports" / "fourrooms-gate-diagnosis.json"
ORACLE_JSON = ROOT / "reports" / "fourrooms-oracle.json"


def test_mixture_arithmetic_on_hand_example():
    cells = {
        ("a", "a"): 1.0, ("a", "b"): 0.0,   # target a: own log says 1.0
        ("b", "a"): 0.0, ("b", "b"): 1.0,   # target b: own log says 1.0
    }
    shares = {"a": {"a": 0.25, "b": 0.75},
              "b": {"a": 0.9, "b": 0.1}}
    # target a: 0.25; target b: 0.1 -> difference 0.15
    got = wb.diff_for_shares(cells, "a", "b", shares)
    assert abs(got - 0.15) < 1e-12


def test_equal_weighting_endpoint_matches_the_diagnosis():
    diagnosis = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    equal_avg = {(e["pair"], e["policy"]): e["equal_weight_average"]
                 for e in diagnosis["dilution"]}
    for pair in sorted({e["pair"] for e in diagnosis["dilution"]}):
        left, right = pair.split("/")
        entries = [e for e in diagnosis["dilution"] if e["pair"] == pair]
        cells = wb.cell_values(entries, left, right)
        got = wb.diff_for_shares(cells, left, right,
                                 wb.equal_shares(left, right))
        expected = equal_avg[(pair, left)] - equal_avg[(pair, right)]
        assert abs(got - expected) < 1e-9


def test_admissible_range_inverts_a_known_linear_function():
    lo, hi = 0.4, 0.6
    # Difference 0.3 + 0.4*lambda crosses 0.4 at 0.25 and 0.6 at 0.75.
    got = wb.admissible_lambda(
        {("a", "a"): 0.3, ("a", "b"): 0.7,
         ("b", "a"): 0.0, ("b", "b"): 0.0},
        "a", "b", lo, hi)
    assert abs(got["lo_crossing"] - 0.25) < 1e-9
    assert abs(got["hi_crossing"] - 0.75) < 1e-9
    assert got["contains_half"] is True
    assert got["contains_zero"] is False


def test_committed_weighting_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no weighting artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    diagnosis = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    oracle = {
        (p["a"], p["b"]): p
        for p in json.loads(ORACLE_JSON.read_text(encoding="utf-8"))["pairs"]
    }

    assert len(summary["results"]) == 2
    assert summary["source"]["new_data"] is False

    for r in summary["results"]:
        left, right = r["pair"].split("/")
        o = oracle[(left, right)]
        assert r["oracle"]["lo"] == o["lo"] and r["oracle"]["hi"] == o["hi"]

        for name, w in r["weightings"].items():
            assert w["inside"] == (o["lo"] <= w["difference"] <= o["hi"])

        a = r["admissible"]
        assert 0.0 <= a["admissible_lower"] <= a["admissible_upper"] <= 1.0
        assert a["contains_zero"] is True
        # The exact crossing points must bracket the admissible range.
        assert a["lo_crossing"] <= a["hi_crossing"]

        entries = [e for e in diagnosis["dilution"] if e["pair"] == r["pair"]]
        cells = wb.cell_values(entries, left, right)
        for target, lam in r["ess_lambda"].items():
            assert 0.0 <= lam <= 1.0
            weights = wb.ess_shares(entries, left, right)[target]
            expected = weights[right] / sum(weights.values())
            assert abs(lam - expected) < 1e-12
        # ESS weighting must equal the mixture built from those lambdas.
        shares = {
            target: {left: 1.0 - lam, right: lam}
            for target, lam in r["ess_lambda"].items()
        }
        assert abs(wb.diff_for_shares(cells, left, right, shares)
                   - r["weightings"]["ess"]["difference"]) < 1e-12

    assert MD_PATH.read_text(encoding="utf-8") == wb.render(summary)
