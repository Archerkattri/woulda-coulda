"""Explain the W2 gate failure from the committed artifacts.

The gate failed: every estimator has the oracle's sign but every estimate lies
below the oracle's interval. This script asks where the missing difference
went, using only `fourrooms-pairwise-gate.json`, `fourrooms-pairwise-logs.json`
and `fourrooms-oracle.json` -- no rollouts are re-run.

Two facts are put next to each other:

1. The pooled per-pair estimate of a policy is close to the equal-weight
   average of the two per-logger SNIS cells for that policy. That is what
   dilution means: the pooled normaliser sums weights from both logs, so the
   log that says little about the target still contributes about half the
   weight mass.

2. The counterfactual that uses only the goal-seeking log's cells. It is
   reported because it isolates the mechanism, and it is labelled post hoc:
   it was chosen after seeing the failure and is not a gate result.

Writes `reports/fourrooms-gate-diagnosis.md` and `.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "reports" / "fourrooms-pairwise-gate.json"
LOGS = ROOT / "reports" / "fourrooms-pairwise-logs.json"
ORACLE = ROOT / "reports" / "fourrooms-oracle.json"

# The member of each pair whose log reaches the goal; it carries the pair
# difference. Named here so the counterfactual cannot be silently re-picked.
INFORMATIVE = {
    ("goal_seek", "wall_follow_left"): "goal_seek",
    ("perturbed_goal_seek", "wall_follow_right"): "perturbed_goal_seek",
}


def load():
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    logs = json.loads(LOGS.read_text(encoding="utf-8"))
    oracle = json.loads(ORACLE.read_text(encoding="utf-8"))
    cells = {
        (c["pair"], c["logger"], c["target"]): c for c in logs["cells"]
    }
    oracle_pairs = {(p["a"], p["b"]): p for p in oracle["pairs"]}
    return gate, logs, cells, oracle_pairs


def compute() -> dict:
    gate, logs, cells, oracle_pairs = load()
    rows, dilution, counterfactual = [], [], []

    for cell in gate["results"]:
        left, right = cell["pair"]
        o = oracle_pairs[(left, right)]
        pair_name = f"{left}/{right}"
        for est in ("dm", "pdis", "dr", "sndr"):
            g = cell["gate"][est]
            err = g["difference"] - o["diff"]
            rows.append({
                "pair": pair_name,
                "estimator": est,
                "estimate": g["difference"],
                "oracle": o["diff"],
                "error": err,
                "error_in_oracle_se": err / o["se"],
                "sign_matches": g["sign_matches"],
                "inside_oracle_interval": g["inside_oracle_interval"],
                "passes": g["passes"],
            })

        # Dilution: pooled PDIS against the equal-weight average of the two
        # per-logger SNIS cells, one row per policy.
        for target in (left, right):
            a = cells[(pair_name, left, target)]["snis_value"]
            b = cells[(pair_name, right, target)]["snis_value"]
            pooled = cell["values"][target]["pdis"]
            dilution.append({
                "pair": pair_name,
                "policy": target,
                "logger_cells": [a, b],
                "equal_weight_average": 0.5 * (a + b),
                "pooled_pdis": pooled,
                "residual": pooled - 0.5 * (a + b),
                "ess_fraction": {
                    left: cells[(pair_name, left, target)]["ess_fraction"],
                    right: cells[(pair_name, right, target)]["ess_fraction"],
                },
            })

        # Post hoc counterfactual: both policies from the informative log.
        info = INFORMATIVE[(left, right)]
        v_left = cells[(pair_name, info, left)]["snis_value"]
        v_right = cells[(pair_name, info, right)]["snis_value"]
        diff = v_left - v_right
        counterfactual.append({
            "pair": pair_name,
            "logger": info,
            "values": {left: v_left, right: v_right},
            "difference": diff,
            "oracle": {"diff": o["diff"], "lo": o["lo"], "hi": o["hi"]},
            "inside_oracle_interval": o["lo"] <= diff <= o["hi"],
        })

    return {
        "source": {
            "gate": str(GATE.relative_to(ROOT)),
            "logs": str(LOGS.relative_to(ROOT)),
            "oracle": str(ORACLE.relative_to(ROOT)),
            "dataset_sha256": gate["dataset_sha256"],
        },
        "errors": rows,
        "dilution": dilution,
        "counterfactual": counterfactual,
        "gate_pass": gate["gate_pass"],
        "gate_estimator": gate["protocol"]["gate_estimator"],
    }


def render(summary: dict) -> str:
    rows = summary["errors"]
    lines = [
        "# Why the gate failed: pooling dilutes the pair difference",
        "",
        "Status: **diagnostic on a failed gate.** It explains the failure from "
        "the committed artifacts; it is not a gate result and it cannot turn a "
        "failure into a pass.",
        "",
        f"- gate dataset sha256 `{summary['source']['dataset_sha256']}`",
        f"- gate estimator `{summary['gate_estimator']}`, "
        f"gate pass: **{'yes' if summary['gate_pass'] else 'no'}**",
        "",
        "## Error against the oracle",
        "",
        "| pair | estimator | estimate | oracle | error | error / oracle SE | "
        "sign | inside |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['pair']}` | `{r['estimator']}` | {r['estimate']:.4f} | "
            f"{r['oracle']:.4f} | {r['error']:+.4f} | "
            f"{r['error_in_oracle_se']:+.1f} | "
            f"{'yes' if r['sign_matches'] else 'no'} | "
            f"{'yes' if r['inside_oracle_interval'] else 'no'} |")

    lines += [
        "",
        "All eight cells have the right sign and all eight are below the "
        "oracle interval. Every error is one-signed, so this is not sampling "
        "noise around the truth: the difference is systematically too small. "
        "The size of the miss varies a lot by estimator. The predeclared gate "
        "estimator SNDR misses by 0.025 and 0.015 (4.4 and 4.2 oracle SEs); DR "
        "by 0.049 and 0.020 (8.5 and 5.7); PDIS and DM are far worse, DM by "
        "0.246 and 0.055 (42.6 and 15.9). The Q-hat baseline is what keeps "
        "SNDR and DR close, and the gate's estimator choice was already the "
        "best of the four.",
        "",
        "## Where the estimate comes from",
        "",
        "Pooled PDIS -- the estimator without a Q-hat baseline -- is close to "
        "the equal-weight average of the two per-logger SNIS cells for the same "
        "policy. Both logs supply comparable normalising mass, so a log that "
        "says little about the target still carries about half the estimate.",
        "",
        "| pair | policy | cells (left logger, right logger) | equal-weight "
        "average | pooled PDIS | residual | ESS / n |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for d in summary["dilution"]:
        a, b = d["logger_cells"]
        ess = ", ".join(f"{v:.3f}" for v in d["ess_fraction"].values())
        lines.append(
            f"| `{d['pair']}` | `{d['policy']}` | {a:.4f}, {b:.4f} | "
            f"{d['equal_weight_average']:.4f} | {d['pooled_pdis']:.4f} | "
            f"{d['residual']:+.4f} | {ess} |")

    lines += [
        "",
        "The residual is at most a few thousandths, so the pooled value is "
        "where the arithmetic says it should be: the fallback log's estimate "
        "of the goal-seeking policy is about 0.025 against a true 0.293, and "
        "it is not being down-weighted. SNDR is dragged less than PDIS because "
        "the Q-hat baseline corrects part of the IS dilution, but not enough.",
        "",
        "## The informative-logger counterfactual (post hoc)",
        "",
        "Both policies evaluated from the log of the pair member that reaches "
        "the goal. **This was chosen after the failure and is not a gate "
        "result.** It is here because it isolates the mechanism.",
        "",
        "| pair | logger | difference | oracle | oracle 95% | inside |",
        "|---|---|---:|---:|---|---|",
    ]
    for c in summary["counterfactual"]:
        o = c["oracle"]
        lines.append(
            f"| `{c['pair']}` | `{c['logger']}` | {c['difference']:.4f} | "
            f"{o['diff']:.4f} | [{o['lo']:.4f}, {o['hi']:.4f}] | "
            f"{'yes' if c['inside_oracle_interval'] else 'no'} |")

    lines += [
        "",
        "Both pairs fall inside the oracle interval when the fallback log is "
        "not pooled in. That is consistent with the dilution reading, and it "
        "is not evidence that the protocol would pass: the counterfactual "
        "drops half the data and was selected after seeing the outcome.",
        "",
        "## Reading",
        "",
        "- The stack orders both pairs correctly: eight of eight signs match.",
        "- The stack does not recover the size of either gap. Even the best "
        "estimator, SNDR, is 0.025 and 0.015 short (4.4 and 4.2 oracle SEs), "
        "and the miss is one-signed across all four estimators.",
        "- The binding constraint at this sample size is the declared pooling, "
        "not the estimators' ability to order the members.",
        "- No estimator passes, so this is not an estimator choice that could "
        "be swapped to rescue the gate.",
        "",
        "## What would have to change (owner decision, none of it done here)",
        "",
        "- More episodes per log. **Tested within range and it does not "
        "help.** `reports/fourrooms-dilution-scaling.md` recomputes the pooled "
        "difference at 500, 1,000, 2,000 and 5,000 episodes per log on this "
        "dataset: it is flat (0.176, 0.176, 0.179, 0.175 against an oracle "
        "0.271 for the first pair; 0.034, 0.035, 0.041, 0.039 against 0.061 "
        "for the second). A modest increase in n is not the fix; beyond 5,000 "
        "is untested.",
        "- A stratified normalisation that weights each log by how much it can "
        "say about the target. **Tested and it does not work either.** "
        "ESS-proportional weights, the textbook choice, leave the first pair "
        "0.078 below the interval, because for the goal-seeking target they "
        "give the fallback log 39% of the weight while the pair tolerates at "
        "most 11.1% (`reports/fourrooms-weighting-bounds.md`).",
        "- Or an acceptance rule that accounts for the estimator's own "
        "sampling error. This was measured and it does not help: the pooled IS "
        "difference has a bootstrap SE of 0.0037 and 0.0038, and the oracle "
        "lies 26 and 6 standard errors away "
        "(`reports/fourrooms-gate-uncertainty.md`). The estimate is precise and "
        "wrong, so widening the rule for variance would still fail.",
        "",
        "## What this does not establish",
        "",
        "- Not that the estimators are broken. Signs are right and SNDR is "
        "within 0.025 of the truth.",
        "- Not a ranking of the bank, and nothing about the other seven "
        "members.",
        "- Not that more data fixes it, and not that the counterfactual "
        "protocol would pass a re-run.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(ROOT / "reports" / "fourrooms-gate-diagnosis.md"))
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
