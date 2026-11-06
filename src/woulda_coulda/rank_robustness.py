"""Rank-robustness re-analysis on RECORDED fourrooms OPE values (no recompute).

Reads the policy x estimator x split grid from lineage and answers:
1. estimator_ranks: do policy ranks replicate for estimators OTHER than
   DR (SNDR/DM/PDIS)? Spearman per estimator across split pairs.
2. uniform_check: for the uniform eval policy (= behavior), PDIS
   weights are exactly 1, so its value must EQUAL the split's
   empirical mean return to float precision — an end-to-end validity
   check of the padding/pscore/eval-dist machinery. SNDR/DR deviate
   via Q-hat control variates (expected finite-sample terms; on full
   thirds ~2e-4) and DM via Q-hat level error — reported, no equality
   claim.
"""
from __future__ import annotations

import json
import math
import sqlite3

from woulda_coulda.prospective import rank_diagnostics, split_rank_corr

SPLITS = ("dev", "select", "final")


def load_ope_grid(
    con: sqlite3.Connection,
    dataset_id: str,
    nuisance_prefix: str | None = "crossfit",
) -> dict:
    """{(split, policy): {estimator: value}} from lineage metrics.

    Rows recorded by different nuisance protocols must not be mixed: a
    database that also holds legacy in-slice rows would otherwise let an
    arbitrary row win. `nuisance_prefix` selects one protocol ("crossfit"
    by default); pass None only to inspect everything.
    """
    rows = con.execute(
        """SELECT r.config_json, r.split, m.value FROM runs r
           JOIN metrics m ON m.run_id = r.run_id
           WHERE r.dataset_id = ? AND m.name = 'ope_value'""",
        (dataset_id,)).fetchall()
    grid: dict[tuple[str, str], dict[str, float]] = {}
    for cfg_json, split, value in rows:
        cfg = json.loads(cfg_json)
        tag = cfg.get("nuisance")
        if nuisance_prefix is not None and not (
            isinstance(tag, str) and tag.startswith(nuisance_prefix)
        ):
            continue
        grid.setdefault((split, cfg["policy"]), {})[cfg["estimator"]] = value
    return grid


def estimator_ranks(grid: dict) -> dict[str, dict]:
    """Per-estimator policy-rank values + Spearman across splits."""
    policies = sorted({p for (_, p) in grid})
    estimators = sorted({e for v in grid.values() for e in v})
    out = {}
    for e in estimators:
        values = {
            s: [grid[(s, p)][e] for p in policies] for s in SPLITS}
        out[e] = {
            "policies": policies,
            "values": values,
            "spearman": split_rank_corr(values),
            "rank_diagnostics": rank_diagnostics(values),
        }
    return out


def uniform_check(grid: dict, split_means: dict[str, float]) -> dict[str, dict]:
    """Per-estimator uniform-policy values vs empirical split means."""
    estimators = sorted({e for v in grid.values() for e in v})
    out = {}
    for e in estimators:
        vals = [grid[(s, "uniform")][e] for s in SPLITS]
        devs = [abs(v - split_means[s]) for v, s in zip(vals, SPLITS)]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        out[e] = {
            "values": vals,
            "std_across_splits": math.sqrt(var),
            "max_abs_dev_from_split_mean": max(devs),
        }
    return out
