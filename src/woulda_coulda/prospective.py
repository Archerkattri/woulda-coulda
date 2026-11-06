"""Prospective live gates (P2 R2): dev/select/final rank protocols.

Two protocols, both honest about scope:

1. systems_rank_corr: do replay-job configs rank the same by throughput on
   dev/select/final Minari thirds? (Guards harness stability; throughput
   gaps across worker counts are large, so high corr is expected.)
2. estimator_rank_corr: do OPE estimators rank the same by |estimate-truth|
   on dev/select/final bandit draws? (Guards OPE-comparison stability.)
   Minari-fed *policy*-value ranking is BLOCKED on missing behavior pscores
   in umaze-v2 and is NOT claimed.

Plus risk_return_table: per-estimator mean/std/Sharpe-like mean/std of
value estimates across seeds (REQUIRED risk-return section input).

Claim discipline (V4 kill criteria): these protocols MEASURE rank
correlation; a ~0 reading means no replay-predicts-fresh claim may be
made, and the report must say so. Tests assert mechanics/determinism,
never a correlation threshold.
"""
from __future__ import annotations

import math

from woulda_coulda.minari_replay import (
    DATASET_ID,
    UMAZE_V2_SHA256,
    run_minari_replay,
)
from woulda_coulda.ope_smoke import TRUTH, run_bandit_ope

ESTIMATORS = ("dm", "pdis", "dr", "sndr")
SYSTEM_CONFIGS = (1, 2, 3, 4, 6, 8)  # n_workers candidates, all real knobs


def dev_select_final(n_episodes: int) -> dict[str, list[int]]:
    """Fixed episode thirds. Final is held out: only final_eval may use it."""
    bounds = [0, n_episodes // 3, 2 * n_episodes // 3, n_episodes]
    names = ("dev", "select", "final")
    return {
        name: list(range(bounds[i], bounds[i + 1]))
        for i, name in enumerate(names)
    }


def _ranks(xs: list[float]) -> list[float]:
    """Average-tie ranks, 1-based (low value -> rank 1)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (Pearson on average-tie ranks)."""
    assert len(a) == len(b) and len(a) >= 2
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((x - mb) ** 2 for x in rb)
    if va == 0 or vb == 0:
        return 1.0 if va == vb else 0.0
    return cov / math.sqrt(va * vb)


def split_rank_corr(split_values: dict[str, list[float]]) -> dict[str, float]:
    """Pairwise Spearman over dev/select/final value lists (aligned)."""
    pairs = (
        ("dev_select", "dev", "select"),
        ("select_final", "select", "final"),
        ("dev_final", "dev", "final"),
    )
    return {k: spearman(split_values[x], split_values[y]) for k, x, y in pairs}


def systems_rank_corr(
    n_workers_choices: tuple[int, ...] = SYSTEM_CONFIGS,
    lineage_con=None,
    splits: dict[str, list[int]] | None = None,
) -> dict:
    """Rank worker-count configs by throughput on each Minari third.

    `splits` override exists for fast tests (tiny slices); full runs
    always use dev_select_final thirds.
    """
    import minari

    from woulda_coulda.lineage import finish_run, record_metric, record_run

    if splits is None:
        ds = minari.load_dataset(DATASET_ID)
        splits = dev_select_final(ds.total_episodes)
    values: dict[str, list[float]] = {s: [] for s in splits}
    for split, idx in splits.items():
        for nw in n_workers_choices:
            out = run_minari_replay(
                DATASET_ID, n_workers=nw, episode_indices=idx
            )
            values[split].append(out["trans_per_sec"])
            if lineage_con is not None:
                run_id = record_run(
                    lineage_con, config={"n_workers": nw}, seed=0,
                    data_hash=UMAZE_V2_SHA256, dataset_id=DATASET_ID,
                    split=split, status="ok")
                record_metric(
                    lineage_con, run_id, "trans_per_sec", out["trans_per_sec"])
                finish_run(lineage_con, run_id, status="ok")
    return {
        "configs": list(n_workers_choices),
        "values": values,
        "spearman": split_rank_corr(values),
    }


def estimator_rank_corr(
    n: int = 20_000, seeds: tuple[int, int, int] = (0, 1, 2)
) -> dict:
    """Rank estimators by |estimate - truth| on dev/select/final draws."""
    split_names = ("dev", "select", "final")
    values: dict[str, list[float]] = {}
    for name, seed in zip(split_names, seeds):
        out = run_bandit_ope(n=n, seed=seed)
        values[name] = [abs(out[e] - TRUTH) for e in ESTIMATORS]
    return {
        "estimators": list(ESTIMATORS),
        "values": values,
        "spearman": split_rank_corr(values),
    }


def risk_return_table(n: int = 20_000, seeds: range = range(10)) -> dict:
    """Per-estimator mean/std/Sharpe-like (mean/std) value across seeds."""
    by_est: dict[str, list[float]] = {e: [] for e in ESTIMATORS}
    for seed in seeds:
        out = run_bandit_ope(n=n, seed=seed)
        for e in ESTIMATORS:
            by_est[e].append(out[e])
    rows = {}
    for e, vals in by_est.items():
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        rows[e] = {
            "mean": mean,
            "std": std,
            "sharpe_like": mean / std if std > 0 else float("inf"),
            "truth": TRUTH,
        }
    return rows
