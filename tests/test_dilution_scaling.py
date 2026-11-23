"""The dilution-trend diagnostic: estimator correctness and artifact sanity.

`pooled_snis` is the only arithmetic in the script, so it is pinned directly:
equal weights must reproduce the pooled mean return, a hand-computed weight
must give the hand-computed value, and adding a constant to every log-weight
must not change the result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import w2_dilution_scaling as ds  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-dilution-scaling.json"
MD_PATH = ROOT / "reports" / "fourrooms-dilution-scaling.md"


def fake_log(returns, logw):
    n = len(returns)
    return {
        "returns": np.asarray(returns, dtype=float),
        "logger_logp": np.zeros(n),
        "target_logp": {"t": np.asarray(logw, dtype=float)},
    }


def test_pooled_snis_equal_weights_is_the_pooled_mean():
    a = fake_log([1.0, 3.0], [0.0, 0.0])
    b = fake_log([5.0], [0.0])
    got = ds.pooled_snis(a, b, "t", np.arange(2), np.arange(1))
    assert abs(got - 3.0) < 1e-12


def test_pooled_snis_matches_hand_computation():
    # Weights 1 and 3 on returns 1 and 3: (1*1 + 3*3) / (1 + 3) = 2.5
    a = fake_log([1.0, 3.0], [0.0, np.log(3.0)])
    empty = fake_log([], [])
    got = ds.pooled_snis(a, empty, "t", np.arange(2), np.array([], dtype=int))
    assert abs(got - 2.5) < 1e-12


def test_pooled_snis_is_shift_invariant_in_log_weights():
    a = fake_log([1.0, 3.0], [0.0, np.log(3.0)])
    shifted = fake_log([1.0, 3.0], [100.0, 100.0 + np.log(3.0)])
    empty = fake_log([], [])
    idx = np.arange(2)
    none = np.array([], dtype=int)
    assert abs(ds.pooled_snis(a, empty, "t", idx, none)
               - ds.pooled_snis(shifted, empty, "t", idx, none)) < 1e-12


def test_committed_trend_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no trend artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    proto = summary["protocol"]

    assert summary["dataset_sha256"]
    assert len(summary["rows"]) == len(proto["sizes"]) * 2

    for row in summary["rows"]:
        assert row["episodes_per_log"] in proto["sizes"]
        assert row["difference_min"] <= row["difference_mean"] <= row["difference_max"]
        assert row["difference_sd"] >= 0.0
        left, right = row["pair"].split("/")
        assert row["values"][left] > 0.0 and row["values"][right] > 0.0
        assert abs(row["difference_mean"]
                   - (row["values"][left] - row["values"][right])) < 1e-9
        assert row["oracle"]["lo"] < row["oracle"]["hi"]

    assert MD_PATH.read_text(encoding="utf-8") == ds.render(summary)
