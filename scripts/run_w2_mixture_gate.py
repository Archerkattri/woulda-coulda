"""The W2 gate on the mixture logger, under the ratified acceptance rule.

Preregistration (docs/W2-POLICY-BANK.md section 5i, committed before this run):

- logger: `mu = 0.7*pi_A + 0.3*pi_B` per declared pair, alpha 0.7 selected by
  the grid rule fixed in section 5h before any cell was computed;
- one log per pair, 5,000 episodes, base seed 21000000, reset seed
  `base_seed + i`, action RNG `default_rng(base_seed + 7919)`;
- data-path acceptance: ESS / n >= 0.10 for both targets of both pairs, and the
  ESS must reproduce the pilot's recorded cells at the same alpha and seed
  exactly. If either fails, the script stops and no estimate is made;
- estimator: SNDR, predeclared. DM, PDIS and DR are diagnostics only;
- acceptance, ratified by the owner on 28 November 2026: for every declared
  pair the SNDR difference must have the oracle's sign and lie inside the
  oracle's simultaneous 95% interval. Both pairs must pass;
- no seed search, no alpha change, no re-run on this dataset. A failure closes
  W2 as a negative result.

Writes `reports/fourrooms-mixture-gate.md` and `.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from run_w2_pairwise_gate import (
    cross_fitted_qhat,
    estimate_all,
    pad_arrays,
    rollout_full,
)
from woulda_coulda.policy_bank import policy_bank
from w2_mixture_logging_pilot import PairMixture, weight_summary
from w2_pairwise_logs import PAIRS, dataset_hash

ROOT = Path(__file__).resolve().parent.parent
ALPHA = 0.7
EPISODES = 5000
BASE_SEED = 21000000
GATE_ESTIMATOR = "sndr"
MIN_ESS = 0.10
PILOT_JSON = ROOT / "reports" / "fourrooms-mixture-logging-pilot.json"
ORACLE_JSON = ROOT / "reports" / "fourrooms-oracle.json"


def generate(episodes: int, base_seed: int) -> dict:
    """Roll out one mixture log per declared pair."""
    import gymnasium as gym
    import minigrid

    if hasattr(minigrid, "register_minigrid_envs"):
        minigrid.register_minigrid_envs()
    env = gym.make("MiniGrid-FourRooms-v0", max_steps=100)
    bank = policy_bank()

    logs = {}
    for left, right in PAIRS:
        members = {left: bank[left], right: bank[right]}
        mixture = PairMixture(f"{left}+{right}", members[left], members[right],
                              ALPHA)
        key = f"{left}|{right}|mixture"
        logs[key] = rollout_full(env, mixture, members, episodes, base_seed)
        print(f"rollout {key}", flush=True)
    env.close()
    return logs


def pilot_cells(pilot: dict, alpha: float, seed: int) -> dict:
    """The pilot's recorded ESS cells at this alpha and seed, keyed by target."""
    cells = {}
    for c in pilot["grid"]:
        if c["alpha"] == alpha and c["seed"] == seed:
            cells[(c["pair"], c["target"])] = c
    return cells


def check_data_path(logs: dict, pilot: dict, alpha: float, seed: int) -> list:
    """ESS acceptance plus an exact match against the pilot's recorded cells.

    The match is the point: it proves the gate is estimating from the same
    trajectories the pilot measured, not merely from logs with the same name.
    """
    recorded = pilot_cells(pilot, alpha, seed)
    if not recorded:
        raise RuntimeError(
            f"pilot has no cells at alpha {alpha} and seed {seed}; refusing to "
            "estimate from logs the data-path check never saw")

    rows = []
    for left, right in PAIRS:
        pair = f"{left}/{right}"
        log = logs[f"{left}|{right}|mixture"]
        for target in (left, right):
            logw = log["target_logp"][target] - log["logger_logp"]
            summary = weight_summary(logw)
            cell = recorded.get((pair, target))
            if cell is None:
                raise RuntimeError(f"pilot has no cell for {pair} {target}")
            if abs(summary["ess_fraction"] - cell["ess_fraction"]) > 1e-9:
                raise RuntimeError(
                    f"{pair} {target}: ESS / n {summary['ess_fraction']:.6f} "
                    f"does not reproduce the pilot's {cell['ess_fraction']:.6f};"
                    " the logs differ from the ones the pilot measured")
            if summary["ess_fraction"] < MIN_ESS:
                raise RuntimeError(
                    f"{pair} {target}: ESS / n "
                    f"{summary['ess_fraction']:.3f} below the {MIN_ESS:.2f} "
                    "data-path threshold; refusing to estimate")
            rows.append({
                "pair": pair,
                "target": target,
                "ess_fraction": summary["ess_fraction"],
                "pilot_ess_fraction": cell["ess_fraction"],
                "max_weight": summary["max_weight"],
            })
    return rows


def compute() -> dict:
    logs = generate(EPISODES, BASE_SEED)
    digest = dataset_hash(logs)

    pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
    data_path = check_data_path(logs, pilot, ALPHA, BASE_SEED)

    oracle = json.loads(ORACLE_JSON.read_text(encoding="utf-8"))
    oracle_pairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}

    results = []
    for left, right in PAIRS:
        asm = pad_arrays([logs[f"{left}|{right}|mixture"]])
        qhat = cross_fitted_qhat(asm, folds=2, seed=BASE_SEED + 17)
        values = {
            name: estimate_all(asm, qhat, asm["evald"][name])
            for name in (left, right)
        }
        o = oracle_pairs[(left, right)]
        cell = {
            "pair": [left, right],
            "episodes": int(asm["n_traj"]),
            "values": values,
            "oracle": {"diff": o["diff"], "lo": o["lo"], "hi": o["hi"],
                       "se": o["se"]},
            "differences": {},
            "gate": {},
        }
        for est in ("dm", "pdis", "dr", "sndr"):
            diff = values[left][est] - values[right][est]
            cell["differences"][est] = diff
            cell["gate"][est] = {
                "difference": diff,
                "sign_matches": bool(np.sign(diff) == np.sign(o["diff"])),
                "inside_oracle_interval": bool(o["lo"] <= diff <= o["hi"]),
                "passes": bool(np.sign(diff) == np.sign(o["diff"])
                               and o["lo"] <= diff <= o["hi"]),
            }
        results.append(cell)
        print(f"pair {left}/{right} done", flush=True)

    gate = {est: all(c["gate"][est]["passes"] for c in results)
            for est in ("dm", "pdis", "dr", "sndr")}
    return {
        "protocol": {
            "status": "preregistered gate run; acceptance rule ratified "
                      "28 November 2026",
            "logger": "mu = alpha*pi_A + (1-alpha)*pi_B per declared pair",
            "alpha": ALPHA,
            "alpha_selection": "section 5h grid rule, fixed before generation",
            "episodes_per_log": EPISODES,
            "base_seed": BASE_SEED,
            "pairs": [list(p) for p in PAIRS],
            "gate_estimator": GATE_ESTIMATOR,
            "acceptance": "sign matches the oracle and the estimate lies "
                          "inside the oracle's simultaneous 95% interval; "
                          "both pairs required",
            "qhat": "Ridge reward-to-go, 2-fold cross-fitted by trajectory",
            "data_path": "ESS / n >= 0.10 and exact match to the pilot cells",
        },
        "dataset_sha256": digest,
        "data_path": data_path,
        "results": results,
        "gate_passes": gate,
        "gate_pass": bool(gate[GATE_ESTIMATOR]),
    }


def render(summary: dict) -> str:
    proto = summary["protocol"]
    results = summary["results"]
    gate = summary["gate_passes"]

    lines = [
        "# W2 gate on the mixture logger: a verdict under the ratified rule",
        "",
        "Status: **the gate, run once on the preregistered mixture logs.** The "
        "acceptance rule was ratified by the owner on 28 November 2026, so this "
        "is reported as a verdict under that rule, not as provisional. It is a "
        "partial order on two pairs, not a ranking of the nine-member bank.",
        "",
        f"- {proto['episodes_per_log']} episodes per log, one mixture log per "
        f"pair, seed `{proto['base_seed']}`",
        f"- logger `{proto['logger']}` with alpha {proto['alpha']} "
        f"({proto['alpha_selection']})",
        f"- dataset sha256 `{summary['dataset_sha256']}`",
        f"- gate estimator `{proto['gate_estimator']}`; acceptance: "
        f"{proto['acceptance']}",
        f"- Q-hat: {proto['qhat']}",
        "",
        "## Data path (checked before any estimate)",
        "",
        "| pair | target | ESS / n | pilot ESS / n | max weight |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary["data_path"]:
        lines.append(
            f"| `{row['pair']}` | `{row['target']}` | "
            f"{row['ess_fraction']:.3f} | {row['pilot_ess_fraction']:.3f} | "
            f"{row['max_weight']:.1f} |")

    lines += [
        "",
        "Each cell reproduces the pilot's recorded ESS at the same alpha and "
        "seed to 1e-9, so the gate is estimating from the trajectories the "
        "pilot measured.",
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
        for est in ("dm", "pdis", "dr", "sndr"):
            g = cell["gate"][est]
            lines.append(
                f"| `{left}`/`{right}` | `{est}` | {g['difference']:.4f} | "
                f"{o['diff']:.4f} | [{o['lo']:.4f}, {o['hi']:.4f}] | "
                f"{'yes' if g['sign_matches'] else 'no'} | "
                f"{'yes' if g['inside_oracle_interval'] else 'no'} | "
                f"{'**pass**' if g['passes'] else 'fail'} |")

    lines += [
        "",
        "## Verdict",
        "",
        f"- Gate estimator `{proto['gate_estimator']}`: "
        f"**{'PASS' if summary['gate_pass'] else 'FAIL'}**.",
        "- By estimator: "
        + ", ".join(f"`{e}` {'pass' if gate[e] else 'fail'}"
                    for e in ("dm", "pdis", "dr", "sndr"))
        + ".",
        "",
        "## Reading",
        "",
        ("**The gate passes under the ratified rule.** Both declared pairs have "
         "the oracle's sign and the SNDR difference lies inside the oracle's "
         "simultaneous 95% interval. That is the outcome the mixture logger "
         "was built to produce: the failed single-policy design was missing "
         "the goal-seeking return mass, and the mixture supplies it by "
         "construction."
         if summary["gate_pass"] else
         "**The gate fails under the ratified rule.** At least one declared "
         "pair misses the oracle's sign or its interval with the predeclared "
         "estimator. The mixture logger fixed the data path, not the "
         "estimate, so the shortfall is not explained by overlap alone."),
        "",
        "The mixture changes what the estimator is asked to do: neither target "
        "generated these logs, so both values are off-policy from the same "
        "data, with step-level ratios bounded by `max(1/alpha, 1/(1-alpha))`. "
        "That is a cleaner comparison than pooling two single-policy logs, and "
        "it is still not a ranking of the bank.",
        "",
        "## What this does not establish",
        "",
        "- Nothing about a nine-member ranking. Only the two declared pairs "
        "were logged.",
        "- Nothing about the estimator's own uncertainty: the rule compares a "
        "point estimate to an oracle interval and does not test the OPE "
        "interval.",
        "- Nothing about other alphas, seeds, horizons or loggers. The alpha "
        "and seeds were fixed before this run and are not to be changed on "
        "this dataset.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(ROOT / "reports" / "fourrooms-mixture-gate.md"))
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute()
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
