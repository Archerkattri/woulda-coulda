"""OPE against the independent oracle for the W2 policy bank.

Estimators are the repository's existing stack (DM, PDIS, DR, SNDR) with the
same cross-fitted Ridge Q-hat and the seeded dev/select/final split, so the
numbers are comparable with `fourrooms-ope.md`. The evaluation policies are
the state-dependent bank in `woulda_coulda.policy_bank`, whose `pi(a|s)` is
exact.

The oracle file comes from `scripts/run_w2_oracle.py` and is independent: its
rollout seeds are disjoint from the dataset seeds, and no oracle data is used
to fit the Q-hat or to choose the bank.

Writes `reports/fourrooms-policy-bank.json` (the numbers) and, through
`w2_ope_report.render`, the markdown. Rendering is separate so the markdown can
be regenerated from the JSON without recomputing the estimators.

The OPE values are single-split estimates without repetition-based intervals;
they are diagnostics for whether the bank is estimable, not a repeated-study
claim.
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
    PSCORE,
    _estimate_all,
    assemble_split,
    fit_qhat_model,
    predict_qhat,
)
from woulda_coulda.policy_bank import BANK_NAMES, policy_bank
from woulda_coulda.prospective import dev_select_final, spearman, splits_sha256
from w2_ope_report import render

ROOT = Path(__file__).resolve().parent.parent


def pad_mask(asm: dict) -> np.ndarray:
    n = len(asm["action"])
    is_pad = np.ones(n, dtype=bool)
    for i, length in enumerate(asm["lengths"]):
        is_pad[i * EPISODE_LEN:i * EPISODE_LEN + int(length)] = False
    return is_pad


def trajectory_weights(asm: dict, evald: np.ndarray) -> np.ndarray:
    """Full-episode PDIS weight for each trajectory (pads contribute 1)."""
    is_pad = pad_mask(asm)
    ratios = np.where(is_pad, 1.0, evald[np.arange(len(evald)), asm["action"]] / PSCORE)
    cumulative = ratios.reshape(-1, EPISODE_LEN).cumprod(axis=1)
    lens = asm["lengths"].astype(int)
    return cumulative[np.arange(len(lens)), lens - 1]


def weight_diagnostics(asm: dict, evald: np.ndarray, w: np.ndarray) -> dict:
    """Distribution of full-episode weights, and the per-decision blow-up.

    Full-episode weights are products of 1..100 per-step ratios, so their
    spread is what decides whether PDIS/DR can work. The per-decision maximum
    is the largest partial product inside any episode, which is the term that
    dominates the DR estimator.
    """
    is_pad = pad_mask(asm)
    ratios = np.where(is_pad, 1.0, evald[np.arange(len(evald)), asm["action"]] / PSCORE)
    partial = ratios.reshape(-1, EPISODE_LEN).cumprod(axis=1)
    lens = asm["lengths"].astype(int)
    per_decision_max = float(partial.max())
    # ESS is scale invariant; normalise first so tiny weights cannot underflow.
    scaled = w / w.max()
    ess = float(scaled.sum() ** 2 / (scaled ** 2).sum())
    order = np.argsort(w)[::-1][:5]
    return {
        "ess": ess,
        "max_weight": float(w.max()),
        "median_weight": float(np.median(w)),
        "q99_weight": float(np.quantile(w, 0.99)),
        "min_weight": float(w.min()),
        "share_below_1e-10": float((w < 1e-10).mean()),
        "argmax_episode_length": int(lens[int(np.argmax(w))]),
        "per_decision_max": per_decision_max,
        "top5": [
            {"weight": float(w[i]), "length": int(lens[i])} for i in order
        ],
    }


def compute(oracle_path: Path) -> tuple[dict, dict]:
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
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
    wdiag: dict[str, dict] = {}
    for name in names:
        policy = bank[name]
        evald = np.stack([policy.action_probs(img) for img in asm["images"]])
        ope[name] = _estimate_all(asm, qhat, evald)
        w = trajectory_weights(asm, evald)
        wdiag[name] = weight_diagnostics(asm, evald, w)

    # Uniform evaluation is the behaviour policy itself, so PDIS must equal the
    # empirical final-split mean return. That is the plumbing check.
    lens = asm["lengths"].astype(int)
    episode_returns = asm["reward"].reshape(-1, EPISODE_LEN).sum(axis=1)[:len(lens)]
    empirical_mean = float(np.mean([episode_returns[i] for i in range(len(lens))]))

    oracle_mean = {n: oracle["means"][n] for n in names}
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
            **wdiag[name],
        }
        for est in ESTIMATORS:
            row[est] = ope[name][est]
        row["dr_error"] = ope[name]["dr"] - oracle_mean[name]
        row["pdis_error"] = ope[name]["pdis"] - oracle_mean[name]
        rows.append(row)

    rank = {est: spearman([ope[n][est] for n in names], [oracle_mean[n] for n in names])
            for est in ESTIMATORS}
    best_oracle = max(names, key=lambda n: oracle_mean[n])
    best_dr = max(names, key=lambda n: ope[n]["dr"])
    best_dm = max(names, key=lambda n: ope[n]["dm"])
    pairs = oracle["pairs"]
    dist = [p for p in pairs if p["distinguishable"]]

    summary = {
        "dataset": DATASET_ID,
        "dataset_sha256": DATASET_SHA256,
        "split_sha256": splits_sha256(splits),
        "final_episodes": len(final),
        "nuisance_episodes": len(nuisance),
        "oracle": str(oracle_path),
        "rows": rows,
        "spearman": rank,
        "empirical_final_mean": empirical_mean,
        "best_oracle": best_oracle,
        "best_dr": best_dr,
        "best_dm": best_dm,
        "regret": oracle_mean[best_oracle] - oracle_mean[best_dr],
        "regret_dm": oracle_mean[best_oracle] - oracle_mean[best_dm],
        "distinguishable_fraction": len(dist) / len(pairs),
        "crit": crit,
    }
    return summary, oracle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default=str(ROOT / "reports" / "fourrooms-oracle.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-policy-bank.md"))
    ap.add_argument(
        "--render-only",
        action="store_true",
        help="re-render the markdown from the existing JSON instead of recomputing",
    )
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
        oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    else:
        summary, oracle = compute(Path(args.oracle))
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    text = render(summary, oracle)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
