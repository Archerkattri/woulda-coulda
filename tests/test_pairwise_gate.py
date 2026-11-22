"""The gate artifact must agree with its inputs and its own rule.

The gate's claim is a sign-and-interval comparison against the oracle, so the
tests pin the mechanics: padding leaves unit weights and one-hot evaluation
probabilities, the cross-fitted Q-hat is zero on pads, the gate's rollout
reproduces the logs generator including its hash, the recorded verdict is
exactly the rule applied to the recorded numbers, and the diagnosis artifact's
arithmetic matches the artifacts it claims to explain.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_w2_pairwise_gate as gate  # noqa: E402
import w2_gate_diagnosis as diag  # noqa: E402
from woulda_coulda.minari_ope import ESTIMATORS  # noqa: E402

JSON_PATH = ROOT / "reports" / "fourrooms-pairwise-gate.json"
MD_PATH = ROOT / "reports" / "fourrooms-pairwise-gate.md"
LOGS_JSON = ROOT / "reports" / "fourrooms-pairwise-logs.json"


def fake_log(lengths, seed=0):
    rng = np.random.default_rng(seed)
    states, actions, rewards, pscores, evals = [], [], [], [], []
    for length in lengths:
        states.append(rng.normal(size=(length, 4)).astype(np.float32))
        actions.append(rng.integers(0, 7, size=length))
        rewards.append(rng.uniform(size=length))
        pscores.append(rng.uniform(0.01, 1.0, size=length))
        evals.append(rng.dirichlet(np.ones(7), size=length).astype(np.float32))
    return {
        "lengths": np.asarray(lengths, dtype=int),
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "pscores": pscores,
        "eval_probs": {"t": evals},
    }


def test_padding_gives_unit_weights_and_one_hot_evals():
    log = fake_log([3, 5, 100])
    asm = gate.pad_arrays([log])
    n = len(asm["action"])

    assert n == 3 * gate.HORIZON
    assert asm["n_traj"] == 3
    assert np.array_equal(asm["lengths"], [3, 5, 100])

    pads = asm["is_pad"]
    assert pads.sum() == (gate.HORIZON - 3) + (gate.HORIZON - 5)
    assert np.all(asm["pscore"][pads] == 1.0)
    assert np.all(asm["pscore"][~pads] > 0.0)
    evald = asm["evald"]["t"]
    assert np.allclose(evald.sum(axis=1), 1.0)
    assert np.allclose(
        evald[pads], np.eye(gate.N_ACTIONS)[asm["action"][pads]])


def test_cross_fitted_qhat_is_zero_on_pads():
    asm = gate.pad_arrays([fake_log([4, 6, 2])])
    qhat = gate.cross_fitted_qhat(asm, folds=2, seed=3)
    assert qhat.shape == (len(asm["action"]), gate.N_ACTIONS)
    assert np.all(qhat[asm["is_pad"]] == 0.0)
    assert np.isfinite(qhat).all()


def test_gate_rollout_matches_the_logs_generator():
    """The gate may only estimate on the accepted dataset.

    The provenance check is a hash equality, so the gate's rollout must
    produce exactly the arrays `w2_pairwise_logs.rollout` produces. This pins
    that equivalence at a few episodes, cheaply, instead of relying on the
    full-run hash comparison alone.
    """
    import gymnasium as gym
    import minigrid

    import w2_pairwise_logs as pw
    from woulda_coulda.policy_bank import policy_bank

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=gate.HORIZON)
    bank = policy_bank()
    left, right = pw.PAIRS[0]
    targets = {left: bank[left], right: bank[right]}
    episodes, seed = 3, 21000000

    rich = gate.rollout_full(env, bank[left], targets, episodes, seed)
    plain = pw.rollout(env, bank[left], targets, episodes, seed)
    env.close()

    for field in ("logger_logp", "returns", "lengths"):
        assert np.array_equal(np.asarray(rich[field]), np.asarray(plain[field]))
    for name in targets:
        assert np.array_equal(rich["target_logp"][name], plain["target_logp"][name])

    key = f"{left}|{right}|{left}"
    assert gate.dataset_hash({key: rich}) == pw.dataset_hash({key: plain})


DIAG_JSON = ROOT / "reports" / "fourrooms-gate-diagnosis.json"
DIAG_MD = ROOT / "reports" / "fourrooms-gate-diagnosis.md"


def test_committed_diagnosis_artifact_is_consistent():
    if not DIAG_JSON.exists():
        pytest.skip("no diagnosis artifact present")
    summary = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    gate = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    assert summary["gate_pass"] == gate["gate_pass"]
    assert summary["source"]["dataset_sha256"] == gate["dataset_sha256"]

    # One row per (pair, estimator), matching the gate exactly.
    assert len(summary["errors"]) == len(gate["results"]) * len(ESTIMATORS)
    for r in summary["errors"]:
        assert abs(r["error"] - (r["estimate"] - r["oracle"])) < 1e-12
        assert r["passes"] == (r["sign_matches"] and r["inside_oracle_interval"])

    # Dilution rows: one per (pair, policy), and the average is the mean of
    # the two per-logger cells.
    assert len(summary["dilution"]) == 2 * len(gate["results"])
    for d in summary["dilution"]:
        a, b = d["logger_cells"]
        assert abs(d["equal_weight_average"] - 0.5 * (a + b)) < 1e-12
        assert abs(d["residual"] - (d["pooled_pdis"] - d["equal_weight_average"])) < 1e-12

    # The counterfactual must use the declared informative member, not
    # whichever log happens to pass.
    for c in summary["counterfactual"]:
        assert c["logger"].startswith(("goal_seek", "perturbed_goal_seek"))
        assert c["logger"] in c["pair"].split("/")

    assert DIAG_MD.read_text(encoding="utf-8") == diag.render(summary)


def test_committed_gate_artifact_is_consistent():
    if not JSON_PATH.exists():
        pytest.skip("no gate artifact present")
    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    logs = json.loads(LOGS_JSON.read_text(encoding="utf-8"))

    assert summary["dataset_sha256"] == logs["dataset_sha256"]
    assert len(summary["results"]) == len(summary["protocol"]["pairs"])

    for cell in summary["results"]:
        left, right = cell["pair"]
        assert cell["oracle"]["lo"] < cell["oracle"]["hi"]
        for est, g in cell["gate"].items():
            assert g["sign_matches"] == (
                np.sign(g["difference"]) == np.sign(cell["oracle"]["diff"]))
            assert g["inside_oracle_interval"] == (
                cell["oracle"]["lo"] <= g["difference"] <= cell["oracle"]["hi"])
            assert g["passes"] == (
                g["sign_matches"] and g["inside_oracle_interval"])
            assert abs(g["difference"]
                       - (cell["values"][left][est]
                          - cell["values"][right][est])) < 1e-9

    est = summary["protocol"]["gate_estimator"]
    assert summary["gate_pass"] == all(
        cell["gate"][est]["passes"] for cell in summary["results"])
    assert summary["gate_passes"][est] == summary["gate_pass"]

    assert MD_PATH.read_text(encoding="utf-8") == gate.render(summary)
