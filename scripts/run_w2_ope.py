"""OPE against the independent oracle for the W2 policy bank.

Estimators are the repository's existing stack (DM, PDIS, DR, SNDR) with the
same cross-fitted Ridge Q-hat and the seeded dev/select/final split, so the
numbers are comparable with `fourrooms-ope.md`. The evaluation policies are
the state-dependent bank in `woulda_coulda.policy_bank`, whose `pi(a|s)` is
exact.

The oracle file comes from `scripts/run_w2_oracle.py` and is independent:
its rollout seeds are disjoint from the dataset seeds, and no oracle data is
used to fit the Q-hat or to choose the bank.

Writes `reports/fourrooms-policy-bank.md` and a JSON summary. The OPE values
are single-split estimates without repetition-based intervals; they are
diagnostics for whether the bank is estimable, not a repeated-study claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    EPISODE_LEN,
    ESTIMATORS,
    N_ACTIONS,
    PSCORE,
    _estimate_all,
    assemble_split,
    fit_qhat_model,
    predict_qhat,
)
from woulda_coulda.policy_bank import BANK_NAMES, policy_bank
from woulda_coulda.prospective import dev_select_final, spearman, splits_sha256

ROOT = Path(__file__).resolve().parent.parent


def trajectory_weights(asm: dict, evald: np.ndarray) -> np.ndarray:
    """Full-episode PDIS weight for each trajectory (pads contribute 1)."""
    n = len(asm["action"])
    is_pad = np.ones(n, dtype=bool)
    for i, length in enumerate(asm["lengths"]):
        is_pad[i * EPISODE_LEN:i * EPISODE_LEN + int(length)] = False
    idx = np.arange(n)
    ratios = np.where(is_pad, 1.0, evald[idx, asm["action"]] / PSCORE)
    cumulative = ratios.reshape(-1, EPISODE_LEN).cumprod(axis=1)
    lens = asm["lengths"].astype(int)
    return cumulative[np.arange(len(lens)), lens - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default=str(ROOT / "reports" / "fourrooms-oracle.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-policy-bank.md"))
    args = ap.parse_args()

    oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    bank = policy_bank()
    names = list(BANK_NAMES)

    import minari

    ds = minari.load_dataset(DATASET_ID)
    splits = dev_select_final(ds.total_episodes)
    final = splits["final"]
    nuisance = sorted(splits["dev"] + splits["select"])
    asm = assemble_split(final, keep_images=True)
    nuis = assemble_split(nuisance)
    qhat = predict_qhat(
        fit_qhat_model(nuis["state"], nuis["action"], nuis["reward"]),
        asm["state"],
    )

    ope: dict[str, dict[str, float]] = {}
    ess: dict[str, float] = {}
    max_weight: dict[str, float] = {}
    for name in names:
        policy = bank[name]
        evald = np.stack([policy.action_probs(img) for img in asm["images"]])
        ope[name] = _estimate_all(asm, qhat, evald)
        w = trajectory_weights(asm, evald)
        ess[name] = float(w.sum() ** 2 / (w ** 2).sum())
        max_weight[name] = float(w.max())

    oracle_mean = {n: oracle["means"][n] for n in names}
    # Marginal oracle SE from the stored per-episode returns.
    returns = np.asarray(oracle["returns"])
    oracle_se = {n: float(returns[k].std(ddof=1) / np.sqrt(returns.shape[1]))
                 for k, n in enumerate(names)}
    crit = float(oracle["crit"])

    rows = []
    for name in names:
        row = {
            "policy": name,
            "oracle": oracle_mean[name],
            "oracle_se": oracle_se[name],
            "oracle_lo": oracle_mean[name] - crit * oracle_se[name],
            "oracle_hi": oracle_mean[name] + crit * oracle_se[name],
            "ess": ess[name],
            "max_weight": max_weight[name],
        }
        for est in ESTIMATORS:
            row[est] = ope[name][est]
        row["dr_error"] = ope[name]["dr"] - oracle_mean[name]
        rows.append(row)

    rank = {est: spearman([ope[n][est] for n in names], [oracle_mean[n] for n in names])
            for est in ESTIMATORS}
    best_oracle = max(names, key=lambda n: oracle_mean[n])
    best_dr = max(names, key=lambda n: ope[n]["dr"])
    regret = oracle_mean[best_oracle] - oracle_mean[best_dr]
    pairs = oracle["pairs"]
    dist = [p for p in pairs if p["distinguishable"]]
    tie = [p for p in pairs if not p["distinguishable"]]

    lines = [
        "# FourRooms policy bank: OPE against the independent oracle (W2)",
        "",
        "Status: **diagnostic, single seeded split.** No repetition study has "
        "been run for these OPE values, so they are not presented as a "
        "coverage or ranking guarantee. The oracle values *do* carry Monte "
        "Carlo intervals.",
        "",
        f"- dataset `{DATASET_ID}` (`{DATASET_SHA256[:16]}...`)",
        f"- split sha256 `{splits_sha256(splits)[:16]}...`; final episodes "
        f"{len(final)}; nuisance episodes {len(nuisance)} (dev+select)",
        f"- oracle: {oracle['protocol']['episodes_per_policy']} rollouts per "
        f"policy, seeds from {oracle['protocol']['base_seed']}, common random "
        f"numbers, {oracle['protocol']['interval_rule']}",
        f"- simulator: minigrid {oracle['simulator']['minigrid']}, gymnasium "
        f"{oracle['simulator']['gymnasium']}",
        f"- bank source sha256 `{oracle['bank']['source_sha256'][:16]}...`",
        "",
        "## Oracle values and simultaneous intervals",
        "",
        "| policy | oracle | 95% simultaneous CI | ESS (PDIS) | max weight |",
        "|---|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['oracle']:.4f} | "
            f"[{row['oracle_lo']:.4f}, {row['oracle_hi']:.4f}] | "
            f"{row['ess']:.2f} | {row['max_weight']:.3g} |")
    lines += [
        "",
        f"Distinguishable pairs: **{len(dist)}/{len(pairs)} "
        f"({len(dist)/len(pairs):.3f})**, against the 0.20 prerequisite. "
        f"Critical value {crit:.3f}.",
        "",
        "## OPE estimates on the final split",
        "",
        "| policy | DM | PDIS | DR | SNDR | DR - oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['dm']:.4f} | {row['pdis']:.4f} | "
            f"{row['dr']:.4f} | {row['sndr']:.4f} | {row['dr_error']:+.4f} |")
    lines += [
        "",
        f"Spearman rank correlation with the oracle: DM {rank['dm']:.3f}, "
        f"PDIS {rank['pdis']:.3f}, DR {rank['dr']:.3f}, "
        f"SNDR {rank['sndr']:.3f}.",
        "",
        f"Oracle-best policy `{best_oracle}`; DR-best policy `{best_dr}`; "
        f"regret of the DR choice {regret:.4f}.",
        "",
        "## Overlap diagnostics",
        "",
        "The logged behaviour is uniform (`pscore = 1/7`). The bank spans "
        "uniform floors from 0.05 to 0.7, and the table shows the consequence: "
        "full-episode importance weights for the near-deterministic members "
        "collapse (ESS near 1, astronomically large maximum weights), so PDIS "
        "and the importance term of DR are driven by a handful of "
        "trajectories. Those members are not estimable from this behaviour "
        "policy at a 100-step horizon, regardless of the estimator.",
        "",
        "Members with a large uniform floor (0.7, and to a lesser extent 0.2) "
        "retain usable effective sample sizes. The correct reading is not "
        "'DR fails' but 'this bank is not estimable from uniform behaviour at "
        "this horizon for the low-floor members'; the oracle can still "
        "distinguish them, which is exactly why the bank/oracle pair is the "
        "right instrument for deciding what to do next (shorter horizon, "
        "behaviour-aware logging, or a near-behaviour bank).",
        "",
        "## What this does and does not establish",
        "",
        "- Establishes: the simulator reproduces the logged environment "
        "exactly under replay; the bank's oracle values are separated for "
        f"{len(dist)}/{len(pairs)} pairs; the overlap cliff is measured.",
        "- Does not establish: that OPE can rank this bank; that the OPE "
        "numbers are stable across repetitions; that the bank is optimal or "
        "complete.",
        "",
    ]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "dataset": DATASET_ID,
        "split_sha256": splits_sha256(splits),
        "oracle": args.oracle,
        "rows": rows,
        "spearman": rank,
        "best_oracle": best_oracle,
        "best_dr": best_dr,
        "regret": regret,
        "distinguishable_fraction": len(dist) / len(pairs),
        "crit": crit,
    }
    Path(args.out).with_suffix(".json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
