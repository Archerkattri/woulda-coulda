"""Preregistration and data-path guards for the mixture gate.

The gate must run at exactly the declared alpha, size and seed, and it must
estimate from the trajectories the pilot measured. These tests pin both: the
constants cannot drift, and a log whose ESS does not reproduce the pilot's
recorded cell is refused before any estimator is computed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_w2_mixture_gate as gate  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-mixture-gate.json"
MD_PATH = ROOT / "reports" / "fourrooms-mixture-gate.md"
PAIRS = [("goal_seek", "wall_follow_left"),
         ("perturbed_goal_seek", "wall_follow_right")]


def fake_logs(logw_by_target: dict, episodes: int = 200) -> dict:
    logs = {}
    for left, right in PAIRS:
        pair = f"{left}/{right}"
        logs[f"{left}|{right}|mixture"] = {
            "logger_logp": np.zeros(episodes),
            "target_logp": {
                name: np.asarray(logw_by_target[(pair, name)], dtype=float)
                for name in (left, right)
            },
            "returns": np.zeros(episodes),
            "lengths": np.ones(episodes, dtype=int),
        }
    return logs


def pilot_for(logw_by_target: dict) -> dict:
    grid = []
    for (pair, target), logw in logw_by_target.items():
        logw = np.asarray(logw, dtype=float)
        shift = logw - logw.max()
        w = np.exp(shift)
        ess = float(w.sum() ** 2 / np.sum(w ** 2)) / len(w)
        grid.append({"alpha": gate.ALPHA, "seed": gate.BASE_SEED,
                     "pair": pair, "target": target, "ess_fraction": ess})
    return {"grid": grid}


def test_gate_constants_are_the_preregistered_ones():
    assert gate.ALPHA == 0.7
    assert gate.EPISODES == 5000
    assert gate.BASE_SEED == 21000000
    assert gate.GATE_ESTIMATOR == "sndr"
    assert gate.MIN_ESS == 0.10


def test_data_path_accepts_logs_that_reproduce_the_pilot():
    logw = {(f"{l}/{r}", name): np.zeros(200)
            for l, r in PAIRS for name in (l, r)}
    rows = gate.check_data_path(fake_logs(logw), pilot_for(logw),
                                gate.ALPHA, gate.BASE_SEED)
    assert len(rows) == 4
    assert all(r["ess_fraction"] == 1.0 for r in rows)


def test_data_path_refuses_a_log_the_pilot_did_not_measure():
    logw = {(f"{l}/{r}", name): np.zeros(200)
            for l, r in PAIRS for name in (l, r)}
    pilot = pilot_for(logw)
    pilot["grid"][0]["ess_fraction"] = 0.5
    with pytest.raises(RuntimeError, match="does not reproduce"):
        gate.check_data_path(fake_logs(logw), pilot, gate.ALPHA, gate.BASE_SEED)


def test_data_path_refuses_an_ess_shortfall():
    logw = {(f"{l}/{r}", name): np.zeros(200)
            for l, r in PAIRS for name in (l, r)}
    pair = "goal_seek/wall_follow_left"
    collapsed = np.zeros(200)
    collapsed[0] = 50.0
    logw[(pair, "goal_seek")] = collapsed
    pilot = pilot_for(logw)
    # The pilot cell is recorded as matching, so only the threshold can fire.
    with pytest.raises(RuntimeError, match="below the"):
        gate.check_data_path(fake_logs(logw), pilot, gate.ALPHA, gate.BASE_SEED)


def test_data_path_refuses_an_unrecorded_alpha_or_seed():
    logw = {(f"{l}/{r}", name): np.zeros(200)
            for l, r in PAIRS for name in (l, r)}
    with pytest.raises(RuntimeError, match="no cells"):
        gate.check_data_path(fake_logs(logw), pilot_for(logw), 0.5,
                             gate.BASE_SEED)


def test_committed_gate_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no mixture gate artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    proto = summary["protocol"]

    assert proto["alpha"] == gate.ALPHA
    assert proto["episodes_per_log"] == gate.EPISODES
    assert proto["base_seed"] == gate.BASE_SEED
    assert proto["gate_estimator"] == gate.GATE_ESTIMATOR

    # The data path must be recorded and must clear the threshold.
    assert len(summary["data_path"]) == 4
    for row in summary["data_path"]:
        assert row["ess_fraction"] >= gate.MIN_ESS
        assert abs(row["ess_fraction"] - row["pilot_ess_fraction"]) < 1e-9

    # Every gate cell must follow from the stored differences and oracle.
    for cell in summary["results"]:
        o = cell["oracle"]
        for est, g in cell["gate"].items():
            assert abs(g["difference"]
                       - (cell["values"][cell["pair"][0]][est]
                          - cell["values"][cell["pair"][1]][est])) < 1e-12
            assert g["sign_matches"] == bool(
                np.sign(g["difference"]) == np.sign(o["diff"]))
            assert g["inside_oracle_interval"] == bool(
                o["lo"] <= g["difference"] <= o["hi"])
            assert g["passes"] == (g["sign_matches"]
                                   and g["inside_oracle_interval"])

    expected = all(c["gate"][gate.GATE_ESTIMATOR]["passes"]
                   for c in summary["results"])
    assert summary["gate_pass"] is expected
    assert MD_PATH.read_text(encoding="utf-8") == gate.render(summary)
