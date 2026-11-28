# woulda-coulda — replay + off-policy evaluation + Hyperband (P2)

**What it does:** a CPU-only, SQLite-lineaged harness that replays logged
RL episodes (Minari) at laptop scale, scores candidate policies with
off-policy evaluation (SCOPE-RL zoo: DM/PDIS/DR/SNDR), and tunes replay
topology with Optuna Hyperband — with prospective dev/select/final gates
that decide whether replay-predicted ranks replicate on held-out data.

**What it does NOT claim:** no replay-predicts-fresh policy claim (fourrooms
gate reads WEAK), no HPO/OPE method novelty. Gates measure; claims follow.

## Layout

- `src/woulda_coulda/lineage.py` — SQLite store (runs/metrics/datasets,
  per-run source/runtime provenance, WAL, single-writer, idempotent reruns).
  `runs` is the immutable experiment identity; `run_attempts` records every
  invocation so a retry keeps earlier evidence, and `finish_run` stamps
  `ended_utc`/status. DB: `~/.feasibility/woulda-coulda/`
- `src/woulda_coulda/replay.py` — synthetic multiprocess replay (spawn
  workers, VmHWM peak-RSS, join-before-drain failure gate)
- `src/woulda_coulda/minari_replay.py` — Minari sharded replay (episode
  subsets, timing, HDF5-safe fork/spawn, testable join-drain failure gate)
- `src/woulda_coulda/hyperband_baseline.py` — R1 synthetic-bell study
  (120 trials, seed 123)
- `src/woulda_coulda/real_eval_study.py` — slice-3 study: real Minari
  throughput over worker counts in the same rung loop (nested rungs from the
  seeded dev split, digest recorded per run)
- `src/woulda_coulda/ope_smoke.py` — bandit zoo smoke (exact Q/pscore)
- `src/woulda_coulda/minari_ope.py` — fourrooms OPE (uniform pscore,
  cross-fitted Ridge Q-hat by default, exact-weight padding)
- `src/woulda_coulda/policy_bank.py` — state-dependent FourRooms policies
  with exact `pi(a|s)` from the 7x7 view (goal seek, wall followers, sweeper,
  epsilon-mixtures)
- `src/woulda_coulda/prospective.py` — seeded whole-episode dev/select/final
  split, rank-correlation gates (NaN when a split has no ordering), tie
  diagnostics, and the risk-return table
- `src/woulda_coulda/rank_robustness.py` — re-analysis on recorded values
- `scripts/run_*.py` — full runs writing `reports/*.md` (see below)
- `scripts/inspect_fourrooms_dataset.py` — W2 feasibility facts (read-only)
- `scripts/w2_overlap_horizon.py` — W2 horizon diagnostic: effective sample
  size of the truncated weights against horizon (logged data only)
- `scripts/w2_ope_repetitions.py` — W2 split-sensitivity study: the same OPE
  estimators on several seeded splits of the fixed logged dataset
- `scripts/w2_behavior_logging_pilot.py` — W2 logger-by-target ESS matrix: can
  behaviour-aware logging make the bank estimable at H=100?
- `scripts/w2_pairwise_logs.py` — W2 pairwise logs for the declared pairs, with
  the ESS and plumbing acceptance checks
- `scripts/w2_pairwise_stability.py` — how much of that acceptance depends on
  the seed: ESS across six seeds, with the weight concentration that drives it
- `scripts/run_w2_pairwise_gate.py` — the W2 gate: pools each declared pair's
  logs, cross-fits the Q-hat, and tests sign + containment against the oracle
- `scripts/w2_gate_diagnosis.py` — explains the gate outcome from the committed
  artifacts: per-estimator error and the pooling dilution behind it
- `scripts/w2_dilution_scaling.py` — whether more episodes would shrink the
  dilution: the pooled difference at 500-5,000 episodes per log, same dataset
- `scripts/w2_gate_uncertainty.py` - stratified episode bootstrap of the pooled
  difference: is the gate's shortfall bias or variance?
- `scripts/w2_weighting_bounds.py` - can reweighting the declared logs rescue
  it? Exact lambda range for each pair, against the natural weightings
- `scripts/run_w2_mixture_gate.py` - the preregistered gate on the mixture
  logger: data-path check against the pilot, then SNDR under the ratified rule
- `scripts/w2_mixture_logging_pilot.py` - the approved logging change: a
  per-pair behaviour mixture, swept over a declared alpha grid, weights and ESS
  only (no value estimate)
- `scripts/run_w2_mixture_gate.py` - the preregistered gate on that logger:
  data-path check against the pilot, then SNDR under the ratified rule
- `docs/W2-POLICY-BANK.md` — as-run bank/oracle design, the identified
  generating environment, the overlap cliff, and the pairwise data-path decision
- `tests/` — correctness, data/provenance, OPE and failure-gate checks

## Results (reports/)

- `optuna-baseline.md` — R1 synthetic (120 trials, 95 pruned)
- `slice3-delta.md` — real-eval delta: Hyperband vs unpruned on the seeded
  dev split (both pick 2 workers; single run, identical wall clock, no
  pruning-advantage claim either way)
- `prospective-gates.md` — systems ranks 0.77/0.77/1.00 on the seeded split
  (one timing per config/split, so diagnostic only); bandit estimator ranks
  1.00/0.80/0.80
- `ope-report.md` — risk-return (DR/SNDR ~177 vs PDIS ~130 Sharpe-like)
- `fourrooms-ope.md` — policy-rank gate: WEAK (rho 0.60/0.80/0.80),
  DR explosion at (final, always_left); regenerated on the seeded split with
  cross-fitted Q-hat
- `fourrooms-dataset-facts.md` — measured dataset constraints for W2: 8.9% of
  view-action keys are aliased, reward obeys `1 - 0.9*t/100`, 89.9% final-key
  coverage, stateless policies cannot be informative
- `fourrooms-simulator-validation.md` — the pinned simulator **is** the
  generating environment: 10,174/10,174 logged episodes replay exactly
  (every frame, direction, reward and termination step) from the same reset
  seed with the logged actions; oracle seed overlap 0
- `fourrooms-oracle.json` — 5,000-rollout oracle for the 9-member bank:
  `goal_seek_noisy` 0.3026, `goal_seek` 0.2934, `near_behavior` 0.1943,
  `sweeper` 0.1117, `perturbed_goal_seek` 0.0839, spinners ~0.023,
  `uniform` 0.0188; 32/36 pairs distinguishable (0.889) at a 95% simultaneous
  max-statistic critical value of 2.999
- `fourrooms-policy-bank.md` — OPE against that oracle: **null result for the
  gate.** ESS collapses to ~1 for six members, PDIS → 0, DR goes negative
  (-1.006) because per-decision weights reach 6e5, and the best rank
  correlation is SNDR 0.683 (DR -0.083). The bank is informative but not
  estimable from uniform behaviour at horizon 100. One split, one seed — the
  next entry measures how much of that is the draw
- `fourrooms-ope-repetitions.md` — the same diagnostics on 7 seeded splits:
  the ESS collapse is universal (low/mid-floor members never exceed 4.62
  trajectories, `near_behavior` 18.30), but the rank correlations are not
  (SNDR 0.483-0.900, clearing the 0.8 gate in 2/7 splits; DR -0.167-0.817 in
  1/7), and DR is infeasible in 3-4 of 7 splits rather than in all of them.
  DM's nine values span 0.0062-0.0078 against an oracle span of 0.28, so its
  steady rho near 0.58 is third-decimal structure, not a ranking
- `fourrooms-overlap-horizon.md` — the same cliff measured against horizon:
  ESS/n at H=1..100 per member, and the largest H at which each still keeps
  1% (and 10%) of the sample. Nothing in the bank is estimable at H=100; the
  low-floor members reach 1% only at H<=2 and 10% only at H=1, `near_behavior`
  1% to H=15 and 10% to H=3
- `fourrooms-validation.md` — PDIS == split means to 1e-18 (plumbing valid);
  DM/PDIS ranks stable (1.000) but PDIS carries a 0.167 tie fraction and DM
  is underfit; DR/SNDR replicate at 0.60/0.80/0.80. Signal, not estimator
  choice, is the bottleneck. Undefined pairs, tie fractions and constant
  splits are reported instead of being converted to 1.0.
- `fourrooms-pairwise-logs.md` — the declared pairwise logs: ESS / n 0.103-0.639
  in the four directed cells, plumbing exact, margin tail-driven (largest weight
  134) and measured across six seeds
- `fourrooms-pairwise-gate.md` — the W2 gate on that dataset: **fail under the
  proposed rule.** SNDR 0.2453 against an oracle 0.2706 [0.2533, 0.2879] and
  0.0466 against 0.0611 [0.0507, 0.0714]; all four estimators have the right
  sign in all eight cells and all underestimate the gap
- `fourrooms-gate-diagnosis.md` — why: the pooled value is close to the
  equal-weight average of the two per-logger SNIS cells (residual ≤0.005), so
  the fallback log, which estimates the goal-seeking policy at 0.025 against a
  true 0.293, supplies about half the normalising weight
- `fourrooms-dilution-scaling.md` — and it is not a small-sample effect: the
  pooled difference is flat from 500 to 5,000 episodes per log (0.176 → 0.175
  against an oracle 0.271; 0.034 → 0.039 against 0.061)
- `fourrooms-gate-uncertainty.md` — nor a variance problem: the bootstrap SE is
  0.0037-0.0038 and the oracle lies 26 and 6 SEs outside, so the shortfall is
  bias and widening the rule for estimator uncertainty would still fail
- `fourrooms-weighting-bounds.md` — nor a weighting problem: ESS-proportional
  weights (the textbook stratified fix) leave the first pair 0.078 below the
  interval, and the pair tolerates at most 11% of its estimate on the fallback
  log against the 39% ESS assigns, so reweighting these logs cannot rescue it
- `fourrooms-mixture-logging-pilot.md` - the logging change, piloted: a
  per-pair behaviour mixture clears ESS / n >= 0.10 at alpha 0.7 (worst grid
  cell 0.220; confirmation seeds 0.316-0.573), but the pass is non-monotone in
  alpha and the failed design passed the same check, so this licenses a
  preregistered gate run, not a gate result
- `fourrooms-mixture-gate.md` - the preregistered gate on the mixture: data
  path satisfied (ESS / n 0.220-0.557, exact match to the pilot), but SNDR
  misses both oracle intervals (0.1752 vs 0.2706 and 0.1579 vs 0.0611), so the
  gate fails under the ratified rule and the W2 gate sequence closes as a
  negative result
- `license-check.md` — umaze card has no license field (verified) → CC-BY-4.0 + cite Fu et al. 2020

## Run

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .[test]          # replay + lineage only (no Minari/Optuna)
pip install -e .[test,hpo]      # adds Optuna studies
pip install -e .[test,hpo,minari,ope,sim]   # full experiment stack

python -m pytest tests/ -q                    # core suite (~2 min)
python scripts/run_slice3_study.py            # real-eval study (~5 min)
python scripts/run_prospective_gates.py       # umaze seeded split + bandit
python scripts/run_fourrooms_gates.py         # policy-rank gates (~8 min)
python scripts/run_rank_robustness.py         # re-analysis on lineage
```

Platform support: `src/woulda_coulda/replay.py` reports peak RSS through
`VmHWM` on Linux, `GetProcessMemoryInfo` on Windows, and `ru_maxrss`
elsewhere, so the synthetic harness imports and runs on all three. The
Minari path selects `fork` where available and `spawn` otherwise; the
crash-injection gate is fork-only and skips elsewhere.

Pins: `optuna==5.0.0` (fallback 4.9.0, never mix), `scope-rl==0.2.1`,
`minari>=0.5,<0.6`, torch CPU first. Spec: V4 P2 final (research repo).
`requirements.lock` freezes the resolved experiment stack (80 packages) for
the extras above; regenerate it on an intentional upgrade.
