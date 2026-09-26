"""SCOPE-RL DR smoke on synthetic bandit truth (slice 2).

2-arm bandit, Bernoulli rewards (arm0 p=0.2, arm1 p=0.8), uniform behavior
(pscore 0.5), eval = always arm1 (truth 0.8). Exact Q + exact pscore, so DR
must land on truth; ESS guards weight degeneracy. No DQN training: the
zoo's `estimate_policy_value` takes explicit arrays.

Logged-dict schema (inspected `scope_rl/dataset/synthetic.py`, for future
Minari-fed wiring): size, n_trajectories, step_per_trajectory,
action_type, n_actions, action_dim, action_meaning, action_keys,
state_dim, state_keys, state, action, reward, done, terminal, info,
pscore, behavior_policy, dataset_id.
"""
from __future__ import annotations

import numpy as np

TRUTH = 0.8


def make_bandit(n: int = 20_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    action = rng.integers(0, 2, size=n)
    reward = (rng.random(n) < np.where(action == 1, 0.8, 0.2)).astype(float)
    pscore = np.full(n, 0.5)
    eval_dist = np.zeros((n, 2))
    eval_dist[:, 1] = 1.0
    qhat = np.tile([0.2, 0.8], (n, 1))
    return {
        "step_per_trajectory": 1,
        "action": action,
        "reward": reward,
        "pscore": pscore,
        "evaluation_policy_action_dist": eval_dist,
        "state_action_value_prediction": qhat,
        "gamma": 1.0,
    }


def ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / (w @ w))


def run_bandit_ope(n: int = 20_000, seed: int = 0) -> dict:
    from scope_rl.ope.discrete import (
        DirectMethod,
        DoublyRobust,
        PerDecisionImportanceSampling,
        SelfNormalizedDR,
    )

    kw = make_bandit(n, seed)
    out = {}
    for name, est in [
        ("dm", DirectMethod()),
        ("pdis", PerDecisionImportanceSampling()),
        ("dr", DoublyRobust()),
        ("sndr", SelfNormalizedDR()),
    ]:
        out[name] = float(est.estimate_policy_value(**kw))
    w = kw["evaluation_policy_action_dist"][np.arange(n), kw["action"]] / kw["pscore"]
    out["ess"] = ess(w)
    out["truth"] = TRUTH
    return out
