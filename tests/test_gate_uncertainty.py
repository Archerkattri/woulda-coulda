"""The uncertainty diagnostic: pooled value, bootstrap, artifact sanity.

`pooled_value` is the only estimator in the script, so it is pinned directly.
Three invariants matter:

- equal weights reproduce the pooled mean;
- the value is invariant to a shift in *either* log's log-weights (the shift
  must be shared across logs, or the mixture is silently reweighted -- a bug
  an earlier version had);
- the bootstrap SE matches theory on a three-point sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_gate_uncertainty as un  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-gate-uncertainty.json"
MD_PATH = ROOT / "reports" / "fourrooms-gate-uncertainty.md"
TREND_JSON = ROOT / "reports" / "fourrooms-dilution-scaling.json"


def test_pooled_value_equal_weights_is_the_pooled_mean():
    r = np.array([1.0, 3.0, 5.0])
    logw = np.zeros(3)
    idx = np.arange(3)[None, :]
    got = un.pooled_value(logw, r, logw, r, idx, idx)[0]
    assert abs(got - 3.0) < 1e-12


def test_pooled_value_hand_computed_weight():
    # weights 1 and 3 on returns 1 and 3 -> (1 + 9) / 4 = 2.5
    logw = np.array([0.0, np.log(3.0)])
    r = np.array([1.0, 3.0])
    idx = np.arange(2)[None, :]
    got = un.pooled_value(logw, r, np.ones(0), np.ones(0), idx,
                          np.zeros((1, 0), dtype=int))[0]
    assert abs(got - 2.5) < 1e-12


def test_pooled_value_matches_the_unnormalised_definition():
    """The shared shift must equal the direct exp(logw) computation.

    This is the property the earlier per-log maximum broke: two logs whose
    weight scales differ by a factor of about 150 must still be pooled with
    their original relative weight.
    """
    rng = np.random.default_rng(1)
    logw_a = rng.normal(-1.0, 0.5, size=5)
    logw_b = rng.normal(-6.0, 0.5, size=4)
    r_a = rng.uniform(0.0, 1.0, size=5)
    r_b = rng.uniform(0.0, 1.0, size=4)

    wa, wb = np.exp(logw_a), np.exp(logw_b)
    expected = ((wa * r_a).sum() + (wb * r_b).sum()) / (wa.sum() + wb.sum())

    got = un.pooled_value(logw_a, r_a, logw_b, r_b,
                          np.arange(5)[None, :], np.arange(4)[None, :])[0]
    assert abs(got - expected) < 1e-12


def test_bootstrap_se_matches_theory_on_a_small_sample():
    # Bootstrap SE of the mean of [1, 3, 5] with divisor n is
    # sqrt(2.667 / 3) = 0.943; sampling noise at 4,000 reps is ~0.01.
    r = np.array([1.0, 3.0, 5.0])
    logw = np.zeros(3)
    rng = np.random.default_rng(0)
    reps, n = 4000, 3
    idx = rng.integers(0, n, size=(reps, n))
    vals = un.pooled_value(logw, r, np.ones(0), np.ones(0), idx,
                           np.zeros((reps, 0), dtype=int))
    assert abs(vals.std(ddof=1) - 0.943) < 0.05


def test_committed_uncertainty_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no uncertainty artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    proto = summary["protocol"]

    assert len(summary["results"]) == 2
    assert len({r["pair"] for r in summary["results"]}) == 2
    assert proto["bootstrap_reps"] > 0
    assert summary["dataset_sha256"]

    for r in summary["results"]:
        b = r["bootstrap"]
        o = r["oracle"]
        assert b["lo"] < b["hi"]
        assert b["se"] > 0.0
        assert abs(r["error"] - (r["difference"] - o["diff"])) < 1e-12
        assert abs(r["error_in_bootstrap_se"]
                   - (r["difference"] - o["diff"]) / b["se"]) < 1e-9
        assert r["inside_bootstrap_ci"] == (b["lo"] <= o["diff"] <= b["hi"])
        left, right = r["pair"].split("/")
        assert abs(r["difference"]
                   - (r["values"][left] - r["values"][right])) < 1e-12

    # Cross-check against the trend artifact: at the largest size the trend
    # draws cover the whole log, so it must report the same pooled difference
    # on the same dataset.
    if TREND_JSON.exists():
        trend = json.loads(TREND_JSON.read_text(encoding="utf-8"))
        assert trend["dataset_sha256"] == summary["dataset_sha256"]
        top = max(t["episodes_per_log"] for t in trend["rows"])
        for r in summary["results"]:
            row = next(t for t in trend["rows"]
                       if t["pair"] == r["pair"]
                       and t["episodes_per_log"] == top)
            assert abs(row["difference_mean"] - r["difference"]) < 1e-9

    assert MD_PATH.read_text(encoding="utf-8") == un.render(summary)
