"""OPE on real MiniGrid data with KNOWN behavior pscores (fourrooms-random).

Behavior is uniform-random over 7 discrete actions (verified from data:
each action within 1/7 +/- 0.01) so pscore = 1/7 exactly — no behavior
model needed. Eval policies are fixed (uniform + always-{left,forward,
done}); Q-hat is a Ridge reward-to-go regression that, by default, is
cross-fitted: each evaluation split is scored with a model trained only on
that split's allowed nuisance episodes (final never trains anything). The
legacy in-slice fit remains available for comparison via cross_fit=False.

Variable episode lengths (9..100) are PADDED to T=100 with reward 0,
qhat 0, and IS weight exactly 1 (pscore=eval=1 on pads). Padded steps
contribute 0 to IS/PDIS/DR/DM terms exactly; SNDR stays consistent for
the same (absorbing-pad) MDP value. Documented, not hidden.
"""
from __future__ import annotations

import numpy as np

DATASET_ID = "D4RL/minigrid/fourrooms-random-v0"
DATASET_SHA256 = "579acffbdc615f05cfbe15b727304a64402e2cbba36ff4a8db84fe6a9f341bf3"
N_ACTIONS = 7
PSCORE = 1.0 / N_ACTIONS
EPISODE_LEN = 100
GAMMA = 1.0

# Fixed eval policies: name -> action distribution row (stateless).
POLICIES = {
    "uniform": np.full(N_ACTIONS, 1.0 / N_ACTIONS),
    "always_left": np.eye(N_ACTIONS)[0],
    "always_forward": np.eye(N_ACTIONS)[2],
    "always_done": np.eye(N_ACTIONS)[6],
}
ESTIMATORS = ("dm", "pdis", "dr", "sndr")


def _flat_state(ep) -> np.ndarray:
    img = np.asarray(ep.observations["image"], dtype=float)  # (T,7,7,3)
    d = np.asarray(ep.observations["direction"], dtype=float).reshape(len(img), 1)
    return np.concatenate([img.reshape(len(img), -1), d], axis=1)


def assemble_split(indices: list[int], keep_images: bool = False) -> dict:
    """Padded flat arrays for scope-rl + state features for Q-hat.

    With `keep_images`, the raw 7x7x3 views are kept too (padded like the
    other arrays) so state-dependent policies can be evaluated on the same
    decision states.
    """
    import minari

    ds = minari.load_dataset(DATASET_ID)
    acts, rews, feats, lens, imgs = [], [], [], [], []
    for ep in ds.iterate_episodes(episode_indices=indices):
        a = np.asarray(ep.actions).reshape(-1)
        r = np.asarray(ep.rewards, dtype=float).reshape(-1)
        # Obs run s_0..s_T (T+1 rows); decision states are the first T.
        s = _flat_state(ep)[:len(a)]
        assert len(a) == len(r) == len(s) <= EPISODE_LEN
        lens.append(len(a))
        pad = EPISODE_LEN - len(a)
        if pad:
            a = np.concatenate([a, np.zeros(pad, dtype=int)])
            r = np.concatenate([r, np.zeros(pad)])
            s = np.concatenate([s, np.zeros((pad, s.shape[1]))])
        acts.append(a)
        rews.append(r)
        feats.append(s)
        if keep_images:
            img = np.asarray(ep.observations["image"], dtype=np.uint8)[:len(ep.actions)]
            if pad:
                img = np.concatenate(
                    [img, np.zeros((pad,) + img.shape[1:], dtype=np.uint8)])
            imgs.append(img)
    out = {
        "action": np.concatenate(acts),
        "reward": np.concatenate(rews),
        "state": np.concatenate(feats),
        "lengths": np.array(lens, dtype=int),
        "n_traj": len(indices),
    }
    if keep_images:
        out["images"] = np.concatenate(imgs)
    return out


def fit_qhat_model(state: np.ndarray, action: np.ndarray, reward: np.ndarray):
    """Fit the Ridge reward-to-go model on the given state/action/reward rows."""
    from sklearn.linear_model import Ridge

    T = EPISODE_LEN
    n_traj = len(action) // T
    rtg = np.zeros_like(reward)
    for i in range(n_traj):
        sl = slice(i * T, (i + 1) * T)
        rtg[sl] = np.cumsum(reward[sl][::-1])[::-1]
    onehot = np.eye(N_ACTIONS)[action]
    return Ridge(alpha=1.0).fit(np.concatenate([state, onehot], axis=1), rtg)


def predict_qhat(model, state: np.ndarray) -> np.ndarray:
    """Predict Q-hat (N, n_actions) for arbitrary states with a fitted model."""
    if type(model).__name__ == "Ridge" and type(state) is np.ndarray:
        from sklearn.linear_model import Ridge
        from sklearn.utils.validation import check_array

        if (type(model) is Ridge and state.ndim == 2 and state.dtype.kind in "fiu"
                and not hasattr(model, "feature_names_in_")
                and getattr(model, "n_features_in_", None) == state.shape[1] + N_ACTIONS
                and model.coef_.ndim == 1):
            # The original float64 one-hot columns promote the state before predict.
            x = check_array(state, dtype=np.result_type(state.dtype, np.float64))
            # Each one-hot action selects one coefficient after a shared projection.
            base = x @ model.coef_[:-N_ACTIONS]
            return base[:, None] + model.coef_[-N_ACTIONS:] + model.intercept_

    return np.stack(
        [model.predict(np.concatenate([state, np.tile(e, (len(state), 1))], axis=1))
         for e in np.eye(N_ACTIONS)],
        axis=1,
    )


def fit_qhat(state: np.ndarray, action: np.ndarray, reward: np.ndarray) -> np.ndarray:
    """Ridge reward-to-go regression -> Q-hat (N, n_actions), gamma=1."""
    return predict_qhat(fit_qhat_model(state, action, reward), state)


def _estimate_all(asm: dict, qhat: np.ndarray, policy_dist: np.ndarray) -> dict:
    from scope_rl.ope.discrete import (
        DirectMethod,
        DoublyRobust,
        PerDecisionImportanceSampling,
        SelfNormalizedDR,
    )

    n = len(asm["action"])
    # Padded steps: weight exactly 1 (pscore=eval=1) so rho is unchanged.
    # Exact pad mask from recorded per-trajectory lengths (no inference).
    T = EPISODE_LEN
    is_pad = np.ones(n, dtype=bool)
    for i, L in enumerate(asm["lengths"]):
        is_pad[i * T:i * T + int(L)] = False
    pscore = np.where(is_pad, 1.0, PSCORE)
    if np.ndim(policy_dist) == 1:
        evald = np.tile(policy_dist, (n, 1))
    else:
        evald = np.array(policy_dist, dtype=float, copy=True)
        if evald.shape != (n, N_ACTIONS):
            raise ValueError(
                f"policy_dist must be ({N_ACTIONS},) or ({n}, {N_ACTIONS}), "
                f"got {evald.shape}")
    evald[is_pad] = np.eye(N_ACTIONS)[asm["action"][is_pad]]
    qhat = qhat.copy()
    qhat[is_pad] = 0.0
    kw = dict(
        step_per_trajectory=T, action=asm["action"], reward=asm["reward"],
        pscore=pscore, evaluation_policy_action_dist=evald,
        state_action_value_prediction=qhat, gamma=GAMMA)
    return {
        "dm": float(DirectMethod().estimate_policy_value(**kw)),
        "pdis": float(PerDecisionImportanceSampling().estimate_policy_value(**kw)),
        "dr": float(DoublyRobust().estimate_policy_value(**kw)),
        "sndr": float(SelfNormalizedDR().estimate_policy_value(**kw)),
    }


def policy_values(
    indices: list[int],
    nuisance_indices: list[int] | None = None,
) -> dict[str, dict[str, float]]:
    """{policy: {estimator: value}} on one episode slice.

    With `nuisance_indices`, the Q-hat model is fitted only on those episodes
    (cross-fitting): no evaluation episode trains its own nuisance estimate.
    Without it, the legacy in-slice fit is preserved for comparison.
    """
    asm = assemble_split(indices)
    if nuisance_indices is None:
        qhat = fit_qhat(asm["state"], asm["action"], asm["reward"])
    else:
        nuisance = assemble_split(nuisance_indices)
        qhat = predict_qhat(
            fit_qhat_model(
                nuisance["state"], nuisance["action"], nuisance["reward"]),
            asm["state"],
        )
    return {p: _estimate_all(asm, qhat, d) for p, d in POLICIES.items()}


def split_reward_means(splits: dict[str, list[int]]) -> dict[str, float]:
    """Empirical mean episode return per split (single scan, ground truth
    for the uniform-eval-policy check: behavior IS uniform)."""
    import minari

    ds = minari.load_dataset(DATASET_ID)
    owner: dict[int, str] = {}
    for split, idx in splits.items():
        for i in idx:
            owner[i] = split
    sums: dict[str, float] = {s: 0.0 for s in splits}
    counts: dict[str, int] = {s: 0 for s in splits}
    all_idx = sorted(owner)
    for ep, i in zip(ds.iterate_episodes(episode_indices=all_idx), all_idx):
        s = owner[i]
        sums[s] += float(sum(ep.rewards))
        counts[s] += 1
    return {s: sums[s] / counts[s] for s in splits}


def nuisance_indices_for(split: str, splits: dict[str, list[int]]) -> list[int]:
    """Episodes allowed to train the nuisance model for `split`.

    Final data never trains anything; dev/select cross-fit each other.
    """
    if split == "dev":
        return list(splits.get("select", []))
    if split == "select":
        return list(splits.get("dev", []))
    if split == "final":
        return sorted(list(splits.get("dev", [])) + list(splits.get("select", [])))
    return []


def policy_rank_corr(
    splits: dict[str, list[int]],
    lineage_con=None,
    cross_fit: bool = True,
) -> dict:
    """Rank policies by DR value per split; Spearman across split pairs.

    With `cross_fit` (default), each split's Q-hat is fitted only on that
    split's allowed nuisance episodes, so no evaluation episode trains its
    own nuisance estimate.
    """
    from woulda_coulda.lineage import finish_run, record_metric, record_run
    from woulda_coulda.prospective import (
        rank_diagnostics,
        split_rank_corr,
        splits_sha256,
    )

    names = list(POLICIES)
    values: dict[str, list[float]] = {}
    full: dict[str, dict[str, dict[str, float]]] = {}
    nuisance: dict[str, str] = {}
    for split, idx in splits.items():
        train_idx = nuisance_indices_for(split, splits) if cross_fit else []
        if cross_fit and not train_idx:
            raise ValueError(f"no nuisance episodes available for split {split!r}")
        pv = policy_values(idx, train_idx or None)
        full[split] = pv
        values[split] = [pv[p]["dr"] for p in names]
        nuisance[split] = (
            "crossfit:" + ("dev+select" if split == "final" else
                           "select" if split == "dev" else "dev")
            if cross_fit else "in-slice"
        )
        if lineage_con is not None:
            for p in names:
                for e in ESTIMATORS:
                    run_id = record_run(
                        lineage_con,
                        config={"policy": p, "estimator": e,
                                "nuisance": nuisance[split]},
                        seed=0, data_hash=DATASET_SHA256,
                        dataset_id=DATASET_ID, split=split, status="ok")
                    record_metric(lineage_con, run_id, "ope_value", pv[p][e])
                    finish_run(lineage_con, run_id, status="ok")
    return {
        "policies": names,
        "values": values,
        "full": full,
        "split_sha256": splits_sha256(splits),
        "cross_fit": cross_fit,
        "nuisance": nuisance,
        "spearman": split_rank_corr(values),
        "rank_diagnostics": rank_diagnostics(values),
        "spearman_note": "Spearman over DR policy ranks (n=4 policies); "
                         "NaN means a split had no identifiable ordering.",
    }
