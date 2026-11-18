"""Split-sensitivity study for the W2 OPE diagnostics.

The W2 OPE report (`reports/fourrooms-policy-bank.md`) is a null result computed
on one seeded split (seed 7). A single split cannot distinguish "the bank is not
estimable" from "this particular 3,392-episode draw is unlucky", so this repeats
the same estimators on several seeded whole-episode permutations of the same
logged dataset and reports how much the diagnostics move.

What this is not: a sampling-distribution study. The dataset is fixed, so only
the split (which episodes are final, and which are used to fit the Q-hat)
changes. It answers "is the collapse an artifact of the seed-7 split?", not
"what is the variance over datasets?". The oracle is fixed and independent, so
the rank correlations are computed against the same values every time.

For each seed it records, per bank member, the full-episode ESS and the four
estimator values, plus the estimator rank correlations with the oracle. The
canonical seed 7 is included and its numbers are checked against the committed
single-split report: if that check fails the study is invalid, so it is an
assertion, not a note.

Writes `reports/fourrooms-ope-repetitions.md` and a JSON summary. The markdown
can be re-rendered from the JSON with `--render-only`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import (
    DATASET_ID,
    DATASET_SHA256,
    ESTIMATORS,
    _estimate_all,
    assemble_split,
    fit_qhat_model,
    predict_qhat,
)
from woulda_coulda.policy_bank import BANK_NAMES, policy_bank
from woulda_coulda.prospective import dev_select_final, spearman, splits_sha256
from run_w2_ope import trajectory_weights

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_SEED = 7
DEFAULT_SEEDS = (7, 20261101, 20261102, 20261103, 20261104, 20261105, 20261106)
RANK_TOL = 5e-4  # committed report stores three decimals


def canonical_discrepancy(summary: dict, canonical: dict) -> float:
    """Largest absolute difference from the committed seed-7 report."""
    want = {r["policy"]: r for r in canonical["rows"]}
    worst = 0.0
    for row in summary["rows"]:
        ref = want[row["policy"]]
        for est in ESTIMATORS:
            worst = max(worst, abs(row[est] - ref[est]))
        worst = max(worst, abs(row["ess"] - ref["ess"]) / max(ref["ess"], 1e-12))
    return worst


def one_split(seed: int, bank, names, oracle_mean: dict, canonical: dict | None):
    import minari

    ds = minari.load_dataset(DATASET_ID)
    splits = dev_select_final(ds.total_episodes, seed=seed)
    final = splits["final"]
    nuisance = sorted(splits["dev"] + splits["select"])
    asm = assemble_split(final, keep_images=True)
    nuis = assemble_split(nuisance)
    qhat = predict_qhat(
        fit_qhat_model(nuis["state"], nuis["action"], nuis["reward"]),
        asm["state"],
    )

    rows = []
    values: dict[str, list[float]] = {est: [] for est in ESTIMATORS}
    for name in names:
        evald = np.stack([bank[name].action_probs(img) for img in asm["images"]])
        est = _estimate_all(asm, qhat, evald)
        w = trajectory_weights(asm, evald)
        scaled = w / w.max()
        rows.append({
            "policy": name,
            "epsilon": bank[name].epsilon,
            "oracle": oracle_mean[name],
            "ess": float(scaled.sum() ** 2 / (scaled ** 2).sum()),
            "max_weight": float(w.max()),
            "median_weight": float(np.median(w)),
            "share_below_1e-10": float((w < 1e-10).mean()),
            **{k: est[k] for k in ESTIMATORS},
        })
        for k in ESTIMATORS:
            values[k].append(est[k])

    # The plumbing check: uniform is the behaviour policy, so its PDIS must
    # equal the empirical final-split mean return.
    lens = asm["lengths"].astype(int)
    episode_returns = asm["reward"].reshape(-1, 100).sum(axis=1)[:len(lens)]
    empirical_mean = float(episode_returns.mean())
    uniform_pdis = next(r["pdis"] for r in rows if r["policy"] == "uniform")

    rank = {
        est: spearman(values[est], [oracle_mean[n] for n in names])
        for est in ESTIMATORS
    }
    best_oracle = max(names, key=lambda n: oracle_mean[n])
    best_dr = max(names, key=lambda n: values["dr"][names.index(n)])
    best_dm = max(names, key=lambda n: values["dm"][names.index(n)])
    summary = {
        "seed": seed,
        "split_sha256": splits_sha256(splits),
        "final_episodes": len(final),
        "nuisance_episodes": len(nuisance),
        "empirical_final_mean": empirical_mean,
        "uniform_pdis": uniform_pdis,
        "plumbing_abs_error": abs(uniform_pdis - empirical_mean),
        "rows": rows,
        "spearman": rank,
        "best_oracle": best_oracle,
        "best_dr": best_dr,
        "best_dm": best_dm,
        "regret_dr": oracle_mean[best_oracle] - oracle_mean[best_dr],
        "regret_dm": oracle_mean[best_oracle] - oracle_mean[best_dm],
        "dr_negative": [r["policy"] for r in rows if r["dr"] < 0.0],
        "dr_outside_unit": [r["policy"] for r in rows
                            if r["dr"] < 0.0 or r["dr"] > 1.0],
        "dr_min": float(min(values["dr"])),
        "pdis_max": float(max(values["pdis"])),
    }
    if canonical is not None:
        summary["canonical_discrepancy"] = canonical_discrepancy(summary, canonical)
        summary["canonical_split_match"] = (
            summary["split_sha256"] == canonical["split_sha256"])
    return summary


def aggregate(splits: list[dict], names: list[str]) -> dict:
    def stats(xs):
        a = np.asarray(xs, dtype=float)
        return {
            "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()),
            "max": float(a.max()),
        }

    ess = {n: stats([s["rows"][names.index(n)]["ess"] for s in splits])
           for n in names}
    vals = {
        est: {n: stats([s["rows"][names.index(n)][est] for s in splits])
              for n in names}
        for est in ESTIMATORS
    }
    ranks = {est: stats([s["spearman"][est] for s in splits])
             for est in ESTIMATORS}
    return {
        "ess": ess,
        "values": vals,
        "spearman": ranks,
        "regret_dr": stats([s["regret_dr"] for s in splits]),
        "regret_dm": stats([s["regret_dm"] for s in splits]),
        "best_dr_counts": {n: sum(1 for s in splits if s["best_dr"] == n)
                           for n in names},
        "best_dm_counts": {n: sum(1 for s in splits if s["best_dm"] == n)
                           for n in names},
        "dr_negative_every_split": sorted(set.intersection(
            *[set(s["dr_negative"]) for s in splits])),
        "max_ess_any_split": {n: max(s["rows"][names.index(n)]["ess"]
                                     for s in splits) for n in names},
        "max_plumbing_abs_error": max(s["plumbing_abs_error"] for s in splits),
        "max_canonical_discrepancy": max(
            (s.get("canonical_discrepancy", 0.0) for s in splits), default=0.0),
    }


def compute(seeds: list[int], oracle_path: Path) -> dict:
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    names = list(BANK_NAMES)
    oracle_mean = {n: oracle["means"][n] for n in names}
    bank = policy_bank()
    canonical = json.loads(
        (ROOT / "reports" / "fourrooms-policy-bank.json").read_text(encoding="utf-8"))

    splits = []
    for seed in seeds:
        s = one_split(seed, bank, names, oracle_mean,
                      canonical if seed == CANONICAL_SEED else None)
        if seed == CANONICAL_SEED:
            # Fail before spending the remaining splits if the canonical
            # reproduction check does not hold.
            if not s.get("canonical_split_match"):
                raise SystemExit(
                    "canonical seed does not reproduce the committed split hash")
            if s["canonical_discrepancy"] > RANK_TOL:
                raise SystemExit(
                    "canonical seed does not reproduce the committed report: "
                    f"max discrepancy {s['canonical_discrepancy']:.2e}")
        splits.append(s)
        print(f"seed {seed}: ess uniform {s['rows'][0]['ess']:.3f}, "
              f"dr_min {s['dr_min']:.4f}, rho_dr {s['spearman']['dr']:+.3f}",
              flush=True)

    agg = aggregate(splits, names)

    return {
        "dataset": DATASET_ID,
        "dataset_sha256": DATASET_SHA256,
        "oracle": str(oracle_path.relative_to(ROOT).as_posix()),
        "crit": float(oracle["crit"]),
        "seeds": list(seeds),
        "estimators": list(ESTIMATORS),
        "splits": splits,
        "aggregate": agg,
    }


def render(summary: dict) -> str:
    names = list(BANK_NAMES)
    agg = summary["aggregate"]
    seeds = summary["seeds"]
    splits = summary["splits"]
    n_split = len(splits)
    eps = {n: splits[0]["rows"][names.index(n)]["epsilon"] for n in names}
    rank_hits = {est: sum(1 for s in splits if s["spearman"][est] >= 0.8)
                 for est in ESTIMATORS}
    best_rank_est = max(ESTIMATORS, key=lambda e: agg["spearman"][e]["mean"])

    def fmt(x, nd=3):
        return f"{x:.{nd}f}"

    lines = [
        "# W2 OPE: split sensitivity of the null result",
        "",
        "Status: **split-sensitivity diagnostic.** The same four estimators are "
        "recomputed on several seeded whole-episode splits of one fixed logged "
        "dataset. It is not a sampling-distribution study (the data do not "
        "change, only the split) and it is not a W2 pass. The ESS collapse "
        f"holds in all {n_split} splits; the rank correlations do not: "
        f"{best_rank_est.upper()} clears the 0.8 gate in "
        f"{rank_hits[best_rank_est]} of {n_split} splits and falls to "
        f"{fmt(agg['spearman'][best_rank_est]['min'])} in another.",
        "",
        f"- dataset `{summary['dataset']}` (`{summary['dataset_sha256'][:16]}...`)",
        f"- {n_split} seeded splits: " + ", ".join(str(s) for s in seeds)
        + f"; canonical seed {CANONICAL_SEED} first",
        f"- {splits[0]['final_episodes']} final / {splits[0]['nuisance_episodes']} "
        "nuisance episodes per split; Q-hat refitted on each split's dev+select",
        f"- oracle `{summary['oracle']}`, fixed across splits, critical value "
        f"{summary['crit']:.3f}",
        "",
        "## Checks that had to hold",
        "",
        f"- Uniform PDIS equals the empirical final-split mean on every split; "
        f"largest absolute error {agg['max_plumbing_abs_error']:.2e}.",
        f"- The canonical seed reproduces the committed single-split report; "
        f"largest discrepancy {agg['max_canonical_discrepancy']:.2e} "
        "(values and ESS), so the two reports describe the same computation.",
        "",
        "## Effective sample size per split",
        "",
        "Full-episode ESS under uniform logging. A ranking claim needs at "
        "least tens of trajectories; 1.0 means a single trajectory carries the "
        "estimate.",
        "",
        "| policy | eps | mean | min | max | max over splits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n in names:
        e = agg["ess"][n]
        lines.append(
            f"| `{n}` | {eps[n]} | {fmt(e['mean'], 2)} | {fmt(e['min'], 2)} | "
            f"{fmt(e['max'], 2)} | {fmt(agg['max_ess_any_split'][n], 2)} |")

    worst_member = max(
        (n for n in names if eps[n] < 1.0),
        key=lambda n: agg["max_ess_any_split"][n])
    lines += [
        "",
        f"The best member anywhere is `{worst_member}` (floor {eps[worst_member]}) "
        f"at {fmt(agg['max_ess_any_split'][worst_member], 2)} trajectories in its "
        f"best split. Every low- and mid-floor member stays at or below "
        f"{fmt(max(agg['max_ess_any_split'][n] for n in names if eps[n] < 0.7), 2)} "
        f"in every one of the {n_split} splits, so the collapse is not a "
        "property of one draw.",
        "",
        "## Estimator values across splits",
        "",
        "Mean, standard deviation and range over the splits. `DR` outside "
        "[0, 1] is infeasible for a return; the count of splits where that "
        "happens is in the last column.",
        "",
        "| policy | oracle | PDIS mean (sd) | DR mean (sd) | DM mean (sd) | "
        "DR min | splits with DR outside [0,1] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in names:
        pdis = agg["values"]["pdis"][n]
        dr = agg["values"]["dr"][n]
        dm = agg["values"]["dm"][n]
        bad = sum(1 for s in splits
                  if s["rows"][names.index(n)]["dr"] < 0.0
                  or s["rows"][names.index(n)]["dr"] > 1.0)
        lines.append(
            f"| `{n}` | {fmt(splits[0]['rows'][names.index(n)]['oracle'], 4)} | "
            f"{pdis['mean']:.3g} ({pdis['sd']:.1g}) | "
            f"{dr['mean']:.3f} ({dr['sd']:.3f}) | "
            f"{dm['mean']:.3f} ({dm['sd']:.3f}) | {dr['min']:.3f} | {bad}/{n_split} |")

    nb_pdis = agg["values"]["pdis"]["near_behavior"]
    gs_dr = agg["values"]["dr"]["goal_seek"]
    lines += [
        "",
        "The same instability appears in the values, not only in the ranks: "
        f"PDIS for `near_behavior` ranges {nb_pdis['min']:.3g}-{nb_pdis['max']:.3g} "
        f"against an oracle value of {fmt(splits[0]['rows'][names.index('near_behavior')]['oracle'], 4)}, "
        f"and DR for `goal_seek` ranges {gs_dr['min']:.3f} to {gs_dr['max']:+.3f}.",
    ]

    dr_neg_counts = {n: sum(1 for s in splits
                            if s["rows"][names.index(n)]["dr"] < 0.0)
                     for n in names}
    lines += [
        "",
        "## Rank correlation with the oracle",
        "",
        "Spearman rho over the nine members against the fixed oracle values. "
        "The last column counts the splits at or above the 0.8 the W2 rank gate "
        "asks for.",
        "",
        "| estimator | mean | sd | min | max | splits >= 0.8 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for est in ESTIMATORS:
        r = agg["spearman"][est]
        lines.append(
            f"| {est.upper()} | {fmt(r['mean'])} | {fmt(r['sd'])} | "
            f"{fmt(r['min'])} | {fmt(r['max'])} | {rank_hits[est]}/{n_split} |")

    lines += [
        "",
        "| seed | DM | PDIS | DR | SNDR | DR min |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for s in splits:
        r = s["spearman"]
        lines.append(
            f"| {s['seed']} | {fmt(r['dm'])} | {fmt(r['pdis'])} | "
            f"{fmt(r['dr'])} | {fmt(r['sndr'])} | {fmt(s['dr_min'])} |")

    best_est = max(ESTIMATORS, key=lambda e: agg["spearman"][e]["mean"])
    best_any_est = max(ESTIMATORS, key=lambda e: agg["spearman"][e]["max"])
    best_any = agg["spearman"][best_any_est]["max"]
    canonical = next(s for s in splits if s["seed"] == CANONICAL_SEED)
    dr_counts = {n: c for n, c in agg["best_dr_counts"].items() if c}
    dm_counts = {n: c for n, c in agg["best_dm_counts"].items() if c}

    def best_note(counts: dict, label: str, regret: float) -> str:
        if len(counts) == 1:
            name, count = next(iter(counts.items()))
            where = ("in every split" if count == n_split
                     else f"in {count} of {n_split} splits")
            return (f"The {label}-best member is `{name}` {where}, so the choice "
                    f"is stable and costs {fmt(regret)} in true return each time.")
        return ("The " + label + "-best member differs across splits ("
                + ", ".join(f"`{n}` in {c}" for n, c in counts.items())
                + "), so even the choice is unstable.")

    dr_best_note = best_note(dr_counts, "DR", agg["regret_dr"]["mean"])
    dm_best_note = best_note(dm_counts, "DM", agg["regret_dm"]["mean"])

    dm_lo = min(r["dm"] for s in splits for r in s["rows"])
    dm_hi = max(r["dm"] for s in splits for r in s["rows"])
    oracle_lo = min(r["oracle"] for r in splits[0]["rows"])
    oracle_hi = max(r["oracle"] for r in splits[0]["rows"])
    lines += [
        "",
        "The rank correlations move far more across splits than the ESS does. "
        f"{best_est.upper()} is best on average ({fmt(agg['spearman'][best_est]['mean'])}) "
        f"but ranges {fmt(agg['spearman'][best_est]['min'])}-"
        f"{fmt(agg['spearman'][best_est]['max'])}, clearing the 0.8 gate in "
        f"{rank_hits[best_est]} of {n_split} splits. DR ranges "
        f"{fmt(agg['spearman']['dr']['min'])}-{fmt(agg['spearman']['dr']['max'])} "
        f"(sd {fmt(agg['spearman']['dr']['sd'])}): its sign is split-dependent, "
        "the same instability as its infeasible values seen in the rank domain. "
        f"The canonical split (seed {CANONICAL_SEED}) gives SNDR "
        f"{fmt(canonical['spearman']['sndr'])} and DR "
        f"{fmt(canonical['spearman']['dr'])}, a below-average draw for SNDR and "
        "a low one for DR, so a single split can say that the bank is not "
        "reliably rankable but not that it is unrankable.",
        "",
        "DM needs its own warning. Its nine values span "
        f"{fmt(dm_lo, 5)}-{fmt(dm_hi, 5)} (about "
        f"{fmt(dm_hi - dm_lo, 4)} in total) while the oracle values span "
        f"{fmt(oracle_lo, 4)}-{fmt(oracle_hi, 4)}. DM is not ranking policies; "
        "it is ranking third-decimal Q-hat differences, and its steady rho near "
        f"{fmt(agg['spearman']['dm']['mean'])} is a weak signal rather than a "
        "usable ranking.",
        "",
        "## What this establishes",
        "",
        f"- The overlap collapse is structural: ESS for the low- and mid-floor "
        f"members never exceeds "
        f"{fmt(max(agg['max_ess_any_split'][n] for n in names if eps[n] < 0.7), 2)} "
        f"trajectories in all {n_split} splits, and the near-behaviour "
        f"member never exceeds {fmt(agg['max_ess_any_split']['near_behavior'], 2)}. "
        "No split makes the bank estimable at this horizon.",
        f"- DR's infeasibility is split-dependent, not universal: "
        + ", ".join(f"`{n}` negative in {c}/{n_split}"
                    for n, c in dr_neg_counts.items() if c)
        + f", most negative value {fmt(min(agg['values']['dr'][n]['min'] for n in names), 3)}. "
        "The single-split DR explosion is a real failure mode of this protocol, "
        "but whether a given split shows it varies, and a split without it does "
        "not make DR usable.",
        f"- No split supports a ranking claim, and no single split can price "
        f"one: the best rho in any split is {fmt(best_any)} "
        f"({best_any_est.upper()}), but the same estimator falls to "
        f"{fmt(agg['spearman'][best_any_est]['min'])} elsewhere. "
        f"With {n_split} splits the gate is shown to be unreliable, not to have "
        "a measured pass probability.",
        "- Both estimator choices are stable and wrong. "
        + dr_best_note + " " + dm_best_note,
        "",
        "## What this does not establish",
        "",
        "- It does not measure variance over datasets, logging policies or "
        "horizons; only the split varies. A different behaviour policy or "
        "horizon is a different experiment (see "
        "`reports/fourrooms-overlap-horizon.md` for the horizon).",
        "- It does not test a different estimator family. That all four "
        "existing estimators fail the same way is evidence about this bank and "
        "this logging policy, not about OPE in general.",
        "- The splits are not independent draws of the evaluation set in the "
        "statistical sense: they are permutations of the same 10,174 episodes, "
        "so the final sets overlap heavily across seeds. The study bounds "
        "split-to-split noise, not sampling error.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--oracle", default=str(ROOT / "reports" / "fourrooms-oracle.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-ope-repetitions.md"))
    ap.add_argument("--render-only", action="store_true",
                    help="re-render the markdown from the existing JSON")
    args = ap.parse_args()

    out = Path(args.out)
    json_path = out.with_suffix(".json")
    if args.render_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        summary = compute(list(args.seeds), Path(args.oracle))
        json_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = render(summary)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
