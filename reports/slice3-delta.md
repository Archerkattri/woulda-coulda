# Slice-3 real-eval delta (R1 synthetic vs real; pruned vs unpruned)

- study: woulda-coulda-real-topology; optuna 5.0.0; seed 123; rungs 1/3/9/27 x10 eps (dev third only)
- pruner kwargs: {'min_resource': 1, 'max_resource': 27, 'reduction_factor': 3}

| run | trials | pruned | best t/s | best cfg | wall s | t/s per min |
|---|---|---|---|---|---|
| hyperband-real | 24 | 20 | 47407 | {'n_workers': 4} | 21 | 136868 |
| noprun-real | 12 | 0 | 58863 | {'n_workers': 4} | 40 | 88564 |

R1-synthetic reference (reports/optuna-baseline.md): 120 trials, 95 pruned, best 0.3962 on the synthetic bell — shape comparison only (different objective/units).

Caveats: small-N (24/12); throughput varies with machine load; rung evals include worker startup (honest per-eval cost). No Optuna-dominance claim beyond this table.
