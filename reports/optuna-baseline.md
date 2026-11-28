# Optuna HyperbandPruner baseline (R1)

- rerun_utc: 2026-11-28T21:19:45+00:00
- study_name: woulda-coulda-hyperband-baseline (fresh in-memory study)
- optuna_version: 5.0.0; Python 3.12.10; NumPy 2.5.3; Windows 11
- seed: 123; n_trials: 120; rungs: 1/3/9/27
- pruned: 100
- best_value: -0.0222
- best_params: lr=1.27e-03 depth=5
- repeatability check: two fresh runs produced identical pruning count, best value and parameters.
- The 2026-09-26 record (95 pruned; best 0.3962) is superseded. Its runtime environment was not recorded, so the cause of the result difference is unknown.
- objective: deterministic synthetic bell (log10(lr)=-3, depth=4); real replay_eval plugs into the same rung loop in slice 3.
