"""Can reweighting the declared pairwise logs rescue the gate? Arithmetic says no.

The diagnosis (`reports/fourrooms-gate-diagnosis.md`) established that the
pooled estimator is, to within 0.005, the equal-weight average of two
per-logger SNIS cells, and that the cell which breaks the gate is the fallback
log's estimate of the goal-seeking target (0.025 against a true 0.293).

That suggests the obvious structural fix: weight each log by how much it can
say about the target, instead of averaging them equally. This script costs no
new data and answers whether that can work, for the natural weightings:

- equal weights (what was run);
- weights proportional to ESS, the textbook choice;
- each target's own log only;
- one log for both targets (the diagnosis's informative-only counterfactual).

`lambda` is the share of each target's estimate given to the pair's
right-hand log (the wall-following member in both declared pairs): `lambda = 0`
uses the left log for both targets, `0.5` is equal weighting, `1` uses the
right log only. The pair difference is linear in `lambda`, so the range that
stays inside the oracle interval is solved exactly rather than gridded.

This is a diagnostic on committed numbers, not a gate run, and it changes no
gate verdict. It reports cell arithmetic. Averaging cells is what the
diagnosis does; pooling episodes instead gives 0.1749 and 0.0388 on this
dataset (`reports/fourrooms-gate-uncertainty.md`), and the claim below survives
both, because the shortfalls involved are an order of magnitude larger than
the difference between the two arithmetics.

Writes `reports/fourrooms-weighting-bounds.md` and `.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIAGNOSIS = ROOT / "reports" / "fourrooms-gate-diagnosis.json"
ORACLE = ROOT / "reports" / "fourrooms-oracle.json"


def cell_values(entries: list, left: str, right: str) -> dict:
    """Per-target cell estimates, keyed by (target, logger)."""
    cells = {}
    for e in entries:
        target = e["policy"]
        for logger, value in zip((left, right), e["logger_cells"], strict=True):
            cells[(target, logger)] = float(value)
    return cells


def diff_for_shares(cells: dict, left: str, right: str, shares: dict) -> float:
    """Pair difference when each target's estimate is a two-log mixture.

    `shares` maps target -> {logger: weight}.
    """
    values = {}
    for target in (left, right):
        weights = shares[target]
        total = sum(weights.values())
        values[target] = sum(
            (weight / total) * cells[(target, logger)]
            for logger, weight in weights.items())
    return values[left] - values[right]


def equal_shares(left: str, right: str) -> dict:
    return {left: {left: 0.5, right: 0.5},
            right: {left: 0.5, right: 0.5}}


def own_only_shares(left: str, right: str) -> dict:
    return {left: {left: 1.0, right: 0.0},
            right: {left: 0.0, right: 1.0}}


def ess_shares(entries: list, left: str, right: str) -> dict:
    """ESS-proportional weights, per target."""
    shares = {}
    for e in entries:
        ess = e["ess_fraction"]
        shares[e["policy"]] = {left: float(ess[left]),
                               right: float(ess[right])}
    return shares


def symmetric_lambda_diff(cells: dict, left: str, right: str,
                          lam: float) -> float:
    """Difference when every target gives `lam` of its estimate to the other log."""
    return diff_for_shares(
        cells, left, right,
        {left: {left: 1.0 - lam, right: lam},
         right: {left: 1.0 - lam, right: lam}})


def admissible_lambda(cells: dict, left: str, right: str,
                      lo: float, hi: float) -> dict:
    """Solve the linear difference for the lambda range inside [lo, hi].

    diff(lambda) = a + b*lambda, so the crossing points are exact, not
    gridded. Returns the range intersected with [0, 1].
    """
    a = symmetric_lambda_diff(cells, left, right, 0.0)
    b = symmetric_lambda_diff(cells, left, right, 1.0) - a
    if abs(b) < 1e-15:
        raise SystemExit("difference does not depend on lambda; check cells")
    crossings = sorted(((lo - a) / b, (hi - a) / b))
    lower = max(0.0, crossings[0])
    upper = min(1.0, crossings[1])
    return {
        "at_lambda_0": a,
        "slope": b,
        "lo_crossing": crossings[0],
        "hi_crossing": crossings[1],
        "admissible_lower": lower,
        "admissible_upper": upper,
        "contains_zero": bool(lower <= 0.0 <= upper),
        "contains_half": bool(lower <= 0.5 <= upper),
    }


def compute() -> dict:
    diagnosis = json.loads(DIAGNOSIS.read_text(encoding="utf-8"))
    oracle = json.loads(ORACLE.read_text(encoding="utf-8"))
    opairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}

    equal_avg = {(e["pair"], e["policy"]): e["equal_weight_average"]
                 for e in diagnosis["dilution"]}
    counterfactual = {c["pair"]: c for c in diagnosis["counterfactual"]}

    results = []
    for pair in sorted({e["pair"] for e in diagnosis["dilution"]}):
        left, right = pair.split("/")
        entries = [e for e in diagnosis["dilution"] if e["pair"] == pair]
        cells = cell_values(entries, left, right)
        o = opairs[(left, right)]

        equal = diff_for_shares(cells, left, right, equal_shares(left, right))
        own = diff_for_shares(cells, left, right, own_only_shares(left, right))
        ess = diff_for_shares(cells, left, right,
                              ess_shares(entries, left, right))

        # Pin the equal-weighting endpoint against the committed artifact.
        if abs(equal - (equal_avg[(pair, left)]
                        - equal_avg[(pair, right)])) > 1e-9:
            raise SystemExit(f"equal weighting disagrees with the artifact: {pair}")

        ess_lambda = {}
        for target in (left, right):
            weights = ess_shares(entries, left, right)[target]
            ess_lambda[target] = weights[right] / (weights[left] + weights[right])

        results.append({
            "pair": pair,
            "cells": {f"{target}|{logger}": value
                      for (target, logger), value in cells.items()},
            "ess_fraction": {e["policy"]: e["ess_fraction"] for e in entries},
            "ess_lambda": ess_lambda,
            "oracle": {"diff": o["diff"], "lo": o["lo"], "hi": o["hi"]},
            "weightings": {
                "equal": {"difference": equal,
                          "inside": bool(o["lo"] <= equal <= o["hi"])},
                "ess": {"difference": ess,
                        "inside": bool(o["lo"] <= ess <= o["hi"])},
                "own_only": {"difference": own,
                             "inside": bool(o["lo"] <= own <= o["hi"])},
                "single_log": {
                    "difference": counterfactual[pair]["difference"],
                    "logger": counterfactual[pair]["logger"],
                    "inside": bool(
                        counterfactual[pair]["inside_oracle_interval"]),
                },
            },
            "admissible": admissible_lambda(cells, left, right, o["lo"], o["hi"]),
        })

    return {
        "source": {
            "diagnosis": "reports/fourrooms-gate-diagnosis.json",
            "oracle": "reports/fourrooms-oracle.json",
            "new_data": False,
        },
        "protocol": {
            "quantity": "pair difference of per-target two-log cell mixtures",
            "lambda": "share of each target's estimate given to the pair's "
                      "right-hand log; 0 uses the left log for both targets, "
                      "0.5 is equal weighting, 1 uses the right log only",
            "ess_weights": "proportional to the per-logger ESS fraction",
            "admissible_range": "exact solution of the linear difference "
                                "against the oracle interval, intersected "
                                "with [0, 1]",
        },
        "results": results,
    }


def render(summary: dict) -> str:
    lines = [
        "# Can reweighting the declared logs rescue the gate?",
        "",
        "Status: **diagnostic.** Arithmetic on committed cells; no new data, "
        "no gate run, no change to the verdict.",
        "",
        "The diagnosis showed the pooled estimate is the equal-weight average "
        "of two per-logger cells, and that one cell is badly wrong: the "
        "fallback log estimates the goal-seeking target at 0.025 against a "
        "true 0.293. So the obvious structural fix is to weight each log by "
        "how much it can say about the target. This asks whether that can "
        "work, for the natural weightings.",
        "",
        "`lambda` is the share of each target's estimate given to the pair's "
        "right-hand log, the wall-following member in both declared pairs: "
        "`lambda = 0` uses the left log for both targets, `0.5` is equal "
        "weighting, and `1` uses the right log only.",
        "",
        "| pair | equal (lambda 0.5) | ESS-proportional | each target's own "
        "log | one log for both | oracle |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in summary["results"]:
        w = r["weightings"]
        o = r["oracle"]
        lines.append(
            f"| `{r['pair']}` | {w['equal']['difference']:.4f} | "
            f"{w['ess']['difference']:.4f} | {w['own_only']['difference']:.4f} | "
            f"{w['single_log']['difference']:.4f} "
            f"(`{w['single_log']['logger']}`) | "
            f"{o['diff']:.4f} [{o['lo']:.4f}, {o['hi']:.4f}] |")

    lines += [
        "",
        "Inside the interval: "
        + "; ".join(
            f"`{r['pair']}` -- "
            + (", ".join(name for name, v in r["weightings"].items()
                         if v["inside"]) or "none")
            for r in summary["results"])
        + ".",
        "",
        "## How much of the estimate can the fallback log carry?",
        "",
        "The difference is linear in `lambda`, so the range that keeps the "
        "estimate inside the oracle interval is solved exactly rather than "
        "gridded:",
        "",
        "| pair | admissible `lambda` | keeps `lambda = 0.5`? | ESS share on "
        "the right log, per target |",
        "|---|---|---|---|",
    ]
    for r in summary["results"]:
        a = r["admissible"]
        lam = r["ess_lambda"]
        left, right = r["pair"].split("/")
        lines.append(
            f"| `{r['pair']}` | {a['admissible_lower']:.3f}-"
            f"{a['admissible_upper']:.3f} | "
            f"{'yes' if a['contains_half'] else 'no'} | "
            f"`{left}` {lam[left]:.3f}, `{right}` {lam[right]:.3f} |")

    lines += [
        "",
        "## Reading",
        "",
        "**Reweighting the declared logs does not rescue the gate.** "
        "ESS-proportional weights are the textbook choice, and they leave the "
        "first pair 0.078 below the oracle interval's lower edge: for the "
        "goal-seeking target the fallback log carries 39% of the weight. The "
        "weights there are not degenerate (ESS 0.639, largest weight 134), so "
        "the estimator is not collapsing onto a handful of episodes; it is "
        "dominated by the rare high-weight trajectories that carry the "
        "target's returns, and this log contains too few of them. Its "
        "cross-estimate is 8% of the truth. Whether that is a gap in what the "
        "fallback policy ever visits or a tail this sample missed, no "
        "weighting of these two logs can manufacture the missing return "
        "mass.",
        "",
        "The first pair tolerates at most about 11% of its estimate on the "
        "fallback log; ESS assigns 39%. To reach the oracle interval the "
        "weighting would have to be chosen against the oracle, which is "
        "fitting, so the admissible range is a statement about the design, "
        "not a candidate rule.",
        "",
        "The weightings that do land inside both intervals are the two "
        "on-policy ones: each target's own log (0.2859 and 0.0574) and one "
        "log for both targets (0.2844 and 0.0688). Both estimate every "
        "target from data generated by that target, which is not off-policy "
        "evaluation at all. The first pair's own-log difference clears the "
        "interval by 0.002, and its goal-seeking component, 0.3082, is "
        "itself above the interval's upper edge of 0.2879, so even that "
        "margin is the difference cancelling a shared bias rather than "
        "accuracy.",
        "",
        "So the options that remain are narrower than the earlier framing. "
        "More episodes in the same design do nothing (measured). The "
        "estimator's variance is not the cause (measured). Reweighting the "
        "same logs does nothing (this). What is left is a logging change: a "
        "logger with genuine support over both targets' trajectories, so the "
        "importance weights are bounded by construction rather than "
        "accidentally non-degenerate.",
        "",
        "## What this does not establish",
        "",
        "- Nothing about whether a support-covering logger would pass. That "
        "needs a pilot and then a preregistered run.",
        "- Cell arithmetic differs slightly from pooling episodes (0.1749 "
        "and 0.0388 pooled, against 0.1436 and 0.0341 here); the shortfalls "
        "discussed are an order of magnitude larger than that difference.",
        "- The admissible range uses the oracle interval, which is the gate's "
        "own acceptance object; it is reported as a property of the design, "
        "not as a proposed rule.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(ROOT / "reports" / "fourrooms-weighting-bounds.md"))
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
