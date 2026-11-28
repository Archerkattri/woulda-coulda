# Slice-3 real-eval delta (R1 synthetic vs real; pruned vs unpruned)

- study: woulda-coulda-real-topology; optuna 5.0.0; seed 123; rungs 1/3/9/27 x10 eps (seeded dev split only)
- pruner kwargs: {'min_resource': 1, 'max_resource': 27, 'reduction_factor': 3}
- split sha256: f647116975a2b783...

| run | attempted | complete | pruned | best t/s | best cfg | wall s | t/s per min |
|---|---:|---:|---:|---:|---|---:|---:|
| hyperband-real | 24 | 6 | 18 | 30348 | {'n_workers': 2} | 120 | 15230 |
| noprun-real | 12 | 12 | 0 | 35040 | {'n_workers': 2} | 120 | 17450 |

R1-synthetic reference (reports/optuna-baseline.md): see the current recorded result there; this is a shape comparison only (different objective/units).

Caveats: small-N (24/12); throughput varies with machine load; rung evals include worker startup (honest per-eval cost). Rung episodes come from a seeded permutation, so reads are non-contiguous and slower than the contiguous-prefix record this replaces. Both runs took the same wall clock here, with per-trial dataset loads dominating, so this table shows no pruning advantage and claims neither dominance nor its absence.
