"""The W2 gate: does OPE order the declared pairs correctly?

Protocol (docs/W2-POLICY-BANK.md section 5e): for each declared pair, the
pairwise logs of both members are pooled into one dataset -- every episode
carries its own generator's exact per-step pscore, so pooling is valid -- and
each member's value is estimated from it. The pair's difference is
`V(A) - V(B)`.

Acceptance, as proposed: for every declared pair the SNDR difference must
(a) have the oracle's sign and (b) lie inside the oracle's simultaneous 95%
interval for that pair's true difference. DM, PDIS and DR are reported as
diagnostics and cannot carry the gate.

Provenance: the logs are regenerated deterministically from the declared seed
and their canonical hash must equal the one committed in
`reports/fourrooms-pairwise-logs.json`. If it does not, the script stops: the
gate would otherwise be run on a different dataset than the one accepted.

Q-hat is cross-fitted at the trajectory level (two folds), so the nuisance is
never fitted on the trajectories it scores.

Writes `reports/fourrooms-pairwise-gate.md` and `.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import (
    EPISODE_LEN,
    ESTIMATORS,
    N_ACTIONS,
    fit_qhat_model,
    predict_qhat,
)
from woulda_coulda.policy_bank import policy_bank
from w2_pairwise_logs import PAIRS, dataset_hash

ROOT = Path(__file__).resolve().parent.parent
HORIZON = EPISODE_LEN
BASE_SEED = 21000000
EPISODES = 5000
GATE_ESTIMATOR = "sndr"


def rollout_full(env, policy, targets: dict, episodes: int, base_seed: int):
    """Roll out and keep everything the estimators need.

    The log-probability accumulation matches `w2_pairwise_logs.rollout`
    exactly, so the canonical dataset hash can be checked against the
    committed artifact.
    """
    rng = np.random.default_rng(base_seed + 7919)
    logger_logp = np.zeros(episodes)
    target_logp = {name: np.zeros(episodes) for name in targets}
    returns = np.zeros(episodes)
    lengths = np.zeros(episodes, dtype=int)

    states, actions, rewards, pscores = [], [], [], []
    eval_probs = {name: [] for name in targets}

    for i in range(episodes):
        if i and i % 1000 == 0:
            print(f"  {i}/{episodes} episodes", flush=True)
        obs, _ = env.reset(seed=base_seed + i)
        ep_s, ep_a, ep_r, ep_p = [], [], [], []
        ep_eval = {name: [] for name in targets}
        for _ in range(HORIZON):
            image = obs["image"]
            probs = policy.action_probs(image)
            action = int(rng.choice(len(probs), p=probs))
            logger_logp[i] += np.log(probs[action])
            for name, target in targets.items():
                tp = target.action_probs(image)
                target_logp[name][i] += np.log(tp[action])
                ep_eval[name].append(tp)

            ep_s.append(np.concatenate(
                [np.asarray(image, dtype=np.float32).reshape(-1),
                 np.array([float(obs["direction"])], dtype=np.float32)]))
            ep_a.append(action)
            ep_p.append(float(probs[action]))

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_r.append(float(reward))
            returns[i] += float(reward)
            lengths[i] += 1
            if terminated or truncated:
                break

        states.append(np.stack(ep_s))
        actions.append(np.asarray(ep_a, dtype=int))
        rewards.append(np.asarray(ep_r, dtype=float))
        pscores.append(np.asarray(ep_p, dtype=float))
        for name in targets:
            eval_probs[name].append(np.stack(ep_eval[name]).astype(np.float32))

    return {
        "logger_logp": logger_logp,
        "target_logp": target_logp,
        "returns": returns,
        "lengths": lengths,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "pscores": pscores,
        "eval_probs": eval_probs,
    }


def pad_arrays(logs: list[dict]) -> dict:
    """Concatenate logs into padded per-step arrays for scope-rl."""
    lens, acts, rews, sts, pss = [], [], [], [], []
    eval_probs = {name: [] for name in logs[0]["eval_probs"]}
    for log in logs:
        for i, length in enumerate(log["lengths"]):
            pad = HORIZON - int(length)
            lens.append(int(length))
            acts.append(np.pad(log["actions"][i], (0, pad)))
            rews.append(np.pad(log["rewards"][i], (0, pad)))
            sts.append(np.pad(log["states"][i], ((0, pad), (0, 0))))
            pss.append(np.pad(log["pscores"][i], (0, pad), constant_values=1.0))
            for name in eval_probs:
                block = log["eval_probs"][name][i]
                if pad:
                    block = np.concatenate(
                        [block, np.tile(np.eye(N_ACTIONS)[0], (pad, 1))])
                eval_probs[name].append(block)

    action = np.concatenate(acts)
    n = len(action)
    is_pad = np.ones(n, dtype=bool)
    for i, length in enumerate(lens):
        is_pad[i * HORIZON:i * HORIZON + length] = False

    pscore = np.concatenate(pss)
    pscore[is_pad] = 1.0
    evald = {}
    for name, blocks in eval_probs.items():
        arr = np.concatenate(blocks, axis=0).astype(np.float64)
        arr[is_pad] = np.eye(N_ACTIONS)[action[is_pad]]
        evald[name] = arr

    return {
        "action": action,
        "reward": np.concatenate(rews),
        "state": np.concatenate(sts),
        "lengths": np.asarray(lens, dtype=int),
        "n_traj": len(lens),
        "pscore": pscore,
        "evald": evald,
        "is_pad": is_pad,
    }


def cross_fitted_qhat(asm: dict, folds: int, seed: int) -> np.ndarray:
    """Fit the Ridge Q-hat on one fold of trajectories, predict the other."""
    n_traj = asm["n_traj"]
    order = np.random.default_rng(seed).permutation(n_traj)
    assignment = np.empty(n_traj, dtype=int)
    assignment[order] = np.arange(n_traj) % folds
    qhat = np.zeros((len(asm["action"]), N_ACTIONS))

    for fold in range(folds):
        fit_traj = np.flatnonzero(assignment != fold)
        score_traj = np.flatnonzero(assignment == fold)
        fit_rows = (fit_traj[:, None] * HORIZON
                    + np.arange(HORIZON)[None, :]).reshape(-1)
        score_rows = (score_traj[:, None] * HORIZON
                      + np.arange(HORIZON)[None, :]).reshape(-1)
        model = fit_qhat_model(
            asm["state"][fit_rows], asm["action"][fit_rows],
            asm["reward"][fit_rows])
        qhat[score_rows] = predict_qhat(model, asm["state"][score_rows])

    qhat[asm["is_pad"]] = 0.0
    return qhat


def estimate_all(asm: dict, qhat: np.ndarray, evald: np.ndarray) -> dict:
    """Same estimators as the repository stack, with per-step pscore."""
    from scope_rl.ope.discrete import (
        DirectMethod,
        DoublyRobust,
        PerDecisionImportanceSampling,
        SelfNormalizedDR,
    )

    kw = dict(
        step_per_trajectory=HORIZON,
        action=asm["action"],
        reward=asm["reward"],
        pscore=asm["pscore"],
        evaluation_policy_action_dist=evald,
        state_action_value_prediction=qhat,
        gamma=1.0,
    )
    return {
        "dm": float(DirectMethod().estimate_policy_value(**kw)),
        "pdis": float(PerDecisionImportanceSampling().estimate_policy_value(**kw)),
        "dr": float(DoublyRobust().estimate_policy_value(**kw)),
        "sndr": float(SelfNormalizedDR().estimate_policy_value(**kw)),
    }


def compute(episodes: int, base_seed: int) -> dict:
    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=HORIZON)
    bank = policy_bank()

    logs = {}
    for left, right in PAIRS:
        targets = {left: bank[left], right: bank[right]}
        for logger in (left, right):
            key = f"{left}|{right}|{logger}"
            logs[key] = rollout_full(env, bank[logger], targets, episodes, base_seed)
            print(f"rollout {key}", flush=True)
    env.close()

    # Provenance: the regenerated logs must be the accepted dataset.
    committed = json.loads(
        (ROOT / "reports" / "fourrooms-pairwise-logs.json").read_text(
            encoding="utf-8"))["dataset_sha256"]
    recomputed = dataset_hash(logs)
    if recomputed != committed:
        raise SystemExit(
            f"dataset hash mismatch: recomputed {recomputed}, committed "
            f"{committed}. Refusing to run the gate on a different dataset.")

    oracle = json.loads(
        (ROOT / "reports" / "fourrooms-oracle.json").read_text(encoding="utf-8"))
    oracle_pairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}

    results = []
    for left, right in PAIRS:
        pair_logs = [logs[f"{left}|{right}|{left}"],
                     logs[f"{left}|{right}|{right}"]]
        asm = pad_arrays(pair_logs)
        qhat = cross_fitted_qhat(asm, folds=2, seed=base_seed + 17)

        values = {
            name: estimate_all(asm, qhat, asm["evald"][name])
            for name in (left, right)
        }
        oracle_cell = oracle_pairs[(left, right)]
        cell = {
            "pair": [left, right],
            "episodes": int(asm["n_traj"]),
            "values": values,
            "oracle": {
                "diff": oracle_cell["diff"],
                "lo": oracle_cell["lo"],
                "hi": oracle_cell["hi"],
                "se": oracle_cell["se"],
            },
            "differences": {},
            "gate": {},
        }
        for est in ESTIMATORS:
            diff = values[left][est] - values[right][est]
            cell["differences"][est] = diff
            inside = oracle_cell["lo"] <= diff <= oracle_cell["hi"]
            same_sign = np.sign(diff) == np.sign(oracle_cell["diff"])
            cell["gate"][est] = {
                "difference": diff,
                "sign_matches": bool(same_sign),
                "inside_oracle_interval": bool(inside),
                "passes": bool(same_sign and inside),
            }
        results.append(cell)
        print(f"pair {left}/{right} done", flush=True)

    gate = {
        est: all(cell["gate"][est]["passes"] for cell in results)
        for est in ESTIMATORS
    }
    return {
        "protocol": {
            "episodes_per_log": episodes,
            "base_seed": base_seed,
            "pairs": [list(p) for p in PAIRS],
            "gate_estimator": GATE_ESTIMATOR,
            "acceptance": "sign matches the oracle and the estimate lies "
                          "inside the oracle's simultaneous 95% interval",
            "qhat": "Ridge reward-to-go, 2-fold cross-fitted by trajectory",
        },
        "dataset_sha256": recomputed,
        "results": results,
        "gate_passes": gate,
        "gate_pass": bool(gate[GATE_ESTIMATOR]),
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    results = summary["results"]

    lines = [
        "# W2 gate: does OPE order the declared pairs correctly?",
        "",
        "Status: **the gate, run on the declared pairwise dataset.** It is a "
        "partial order on two pairs, not a ranking of the nine-member bank.",
        "",
        f"- {proto['episodes_per_log']} episodes per log, pooled per pair, "
        f"seed `{proto['base_seed']}`",
        f"- dataset sha256 `{summary['dataset_sha256']}` (verified against "
        "`reports/fourrooms-pairwise-logs.json` before estimating)",
        f"- gate estimator: `{proto['gate_estimator']}`; acceptance: "
        f"{proto['acceptance']}",
        f"- Q-hat: {proto['qhat']}",
        "",
        "## Estimated values",
        "",
        "| pair | policy | DM | PDIS | DR | SNDR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cell in results:
        left, right = cell["pair"]
        for name in (left, right):
            v = cell["values"][name]
            lines.append(
                f"| `{left}`/`{right}` | `{name}` | {v['dm']:.4f} | "
                f"{v['pdis']:.4f} | {v['dr']:.4f} | {v['sndr']:.4f} |")

    lines += [
        "",
        "## Pair differences and the gate",
        "",
        "| pair | estimator | estimate | oracle | oracle 95% | sign | "
        "inside | passes |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for cell in results:
        left, right = cell["pair"]
        o = cell["oracle"]
        for est in ESTIMATORS:
            g = cell["gate"][est]
            lines.append(
                f"| `{left}`/`{right}` | `{est}` | {g['difference']:.4f} | "
                f"{o['diff']:.4f} | [{o['lo']:.4f}, {o['hi']:.4f}] | "
                f"{'yes' if g['sign_matches'] else 'no'} | "
                f"{'yes' if g['inside_oracle_interval'] else 'no'} | "
                f"{'**pass**' if g['passes'] else 'fail'} |")

    gate = summary["gate_passes"]
    lines += [
        "",
        "## Verdict",
        "",
        f"- Gate estimator `{proto['gate_estimator']}`: "
        f"**{'PASS' if summary['gate_pass'] else 'FAIL'}**.",
        "- By estimator: "
        + ", ".join(
            f"`{est}` {'pass' if gate[est] else 'fail'}" for est in ESTIMATORS)
        + ".",
        "",
        "## Reading",
        "",
        "The acceptance rule is strict on purpose: the oracle interval is the "
        "simultaneous one over all 36 pairs, so an estimate must be close to "
        "the true difference, not merely on the right side of zero. A pair "
        "can pass the sign test and still fail the interval test.",
        "",
        "The pairs are nested fallbacks, so this is the easiest case in the "
        "bank. A pass is a lower bound on difficulty: it says the stack "
        "orders two structurally nested pairs, and nothing about the other "
        "seven members.",
        "",
        "## What this does not establish",
        "",
        "- Nothing about a nine-member ranking. Only two pairs were declared, "
        "and only they are reported.",
        "- Nothing about coverage of the estimator's own uncertainty: the "
        "acceptance compares a point estimate to an oracle interval, it does "
        "not test the OPE interval.",
        "- Nothing about other datasets, horizons or logging policies.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument(
        "--out",
        default=str(ROOT / "reports" / "fourrooms-pairwise-gate.md"),
    )
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute(args.episodes, args.seed)
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
