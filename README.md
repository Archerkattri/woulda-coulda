# woulda-coulda

> **Replay reliability + off-policy evaluation harness with prospective gates.**
> A CPU-only, SQLite-lineaged system that replays logged RL episodes at laptop
> scale, scores candidate policies with off-policy evaluation (DM/PDIS/DR/SNDR),
> and tunes replay topology with Optuna Hyperband — with gates that decide
> whether replay-predicted ranks replicate on held-out data.

[![CI](https://img.shields.io/github/actions/workflow/status/Archerkattri/woulda-coulda/ci.yml?branch=main&label=CI)](https://github.com/Archerkattri/woulda-coulda/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)

---

## Who this is for

Researchers and engineers who need to know whether replay-predicted policy
rankings replicate on held-out data — and who want every claim gated by
prospective evidence, not post-hoc analysis. If you are building an
off-policy evaluation pipeline and need to know whether your replay
results are trustworthy, this harness measures that directly.

## What it does

- **Replays logged episodes** (Minari) across workers with peak-RSS tracking
  and a join-before-drain failure gate.
- **Scores policies off-policy** from logged data with exact importance weights
  and cross-fitted Q-hats, so the nuisance is never fitted on the trajectories
  it scores.
- **Tunes replay topology** (worker count, batch shape) with Optuna Hyperband
  under equal-budget comparison.
- **Gates every claim** against prospective data: dev / select / calibration /
  final splits, locked final evaluation, and a policy bank with a 5,000-rollout
  oracle.

## What it does NOT claim

- **No replay-predicts-fresh claim.** The FourRooms gate reads WEAK — replay
  ranks do not reliably replicate on held-out data at horizon 100.
- **No HPO/OPE method novelty.** Gates measure; claims follow.
- **No nine-member ranking.** The W2 gate is a partial order on two nested
  pairs, and it closed as a negative result.

## Key results

| Study | Result |
|---|---|
| **W2 gate (mixture logger)** | FAIL under ratified rule. SNDR 0.1752 vs oracle 0.2706 [0.2533, 0.2879] and 0.1579 vs 0.0611 [0.0507, 0.0714]. Data path satisfied (ESS/n 0.220–0.557, exact match to pilot). Gate sequence closes as negative result. |
| **W2 gate (single-policy logger)** | FAIL. SNDR 0.2453 vs 0.2706 and 0.0466 vs 0.0611; all eight estimator cells have the right sign and all underestimate. |
| **FourRooms OPE** | WEAK. SNDR rank correlation 0.60–0.80; DR explosion at (final, always_left). Cross-fitted Q-hat, seeded splits. |
| **Hyperband slice-3** | Both Hyperband and unpruned select 2 workers; identical wall clock; no pruning advantage claimed. |
| **Systems gate** | Ranks 0.771 / 0.771 / 1.000 (diagnostic only, single timing per config). |

## Limitations (honest)

- **FourRooms is not estimable at H=100.** ESS collapses to ~1 for six of nine
  bank members; PDIS → 0; DR goes negative. The bank is informative but not
  estimable from uniform behaviour at this horizon.
- **No independent statistical review** of F1 yet (packet ready, not commissioned).
- **Historical raw artifacts are unrecoverable** (SQLite WAL snapshot lost);
  historical numerical claims cannot be independently reproduced.
- **Throughput floor** (200k t/s) fails on the maintainer's 9W i7-1250U under
  load; CI does not run it; floor kept as a real regression guard.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .[test]          # replay + lineage only
pip install -e .[test,hpo,minari,ope,sim]   # full experiment stack

python -m pytest tests/ -q                    # core suite (~2 min)
python scripts/run_slice3_study.py            # real-eval study (~5 min)
python scripts/run_fourrooms_gates.py         # policy-rank gates (~8 min)
python scripts/run_rank_robustness.py         # re-analysis on lineage
```

## Architecture

| Component | Purpose |
|---|---|
| `src/woulda_coulda/lineage.py` | SQLite store (runs/metrics/datasets, per-run provenance, WAL, single-writer, idempotent reruns). DB: `~/.feasibility/woulda-coulda/` |
| `src/woulda_coulda/replay.py` | Synthetic multiprocess replay (spawn workers, VmHWM peak-RSS, join-before-drain failure gate) |
| `src/woulda_coulda/minari_replay.py` | Minari sharded replay (episode subsets, timing, HDF5-safe fork/spawn) |
| `src/woulda_coulda/minari_ope.py` | FourRooms OPE (uniform pscore, cross-fitted Ridge Q-hat, exact-weight padding) |
| `src/woulda_coulda/policy_bank.py` | 9 state-dependent FourRooms policies with exact `pi(a\|s)` from the 7×7 view |
| `src/woulda_coulda/prospective.py` | Seeded whole-episode dev/select/final split, rank-correlation gates, tie diagnostics |

## Results index

| Report | Summary |
|---|---|
| `fourrooms-pairwise-gate.md` | W2 gate: fail under proposed rule (SNDR 0.2453 / 0.0466 vs oracle) |
| `fourrooms-mixture-gate.md` | Mixture gate: FAIL (SNDR 0.1752 / 0.1579; data path satisfied) |
| `fourrooms-weighting-bounds.md` | Reweighting cannot rescue (ESS-proportional leaves 0.078 below interval) |
| `fourrooms-gate-uncertainty.md` | Bias, not variance (oracle 26 and 6 SEs outside) |
| `fourrooms-dilution-scaling.md` | Flat 500→5,000 episodes (not small-sample) |
| `fourrooms-mixture-logging-pilot.md` | α=0.7 clears ESS (non-monotone; failed design passed same check) |
| `fourrooms-oracle.json` | 5,000-rollout oracle: 32/36 pairs distinguishable at 95% |
| `fourrooms-ope.md` | Policy-rank gate: WEAK (rho 0.60/0.80/0.80) |
| `fourrooms-dataset-facts.md` | 8.9% aliased keys, reward = 1 − 0.9·t/100, 89.9% final-key coverage |
| `fourrooms-simulator-validation.md` | 10,174/10,174 episodes replay exactly |
| `fourrooms-pairwise-logs.md` | ESS/n 0.103–0.639, plumbing exact, thin margin |
| `fourrooms-gate-diagnosis.md` | Pooling dilution: fallback log estimates goal-seek at 0.025 vs 0.293 |
| `optuna-baseline.md` | R1 synthetic (120 trials, 95 pruned) |
| `slice3-delta.md` | Hyperband vs unpruned: both pick 2 workers, identical wall clock |
| `prospective-gates.md` | Systems ranks 0.77/0.77/1.00 (diagnostic only) |
| `ope-report.md` | Risk-return (DR/SNDR ~177 vs PDIS ~130) |
| `license-check.md` | Umaze card: no license field → CC-BY-4.0 + cite Fu et al. 2020 |

## Design documents

- `docs/W2-POLICY-BANK.md` — as-run bank/oracle design, identified generating
  environment, overlap cliff, pairwise data-path decision, gate results (§5g–§5i)

## Platform

`replay.py` reports peak RSS via `VmHWM` (Linux), `GetProcessMemoryInfo` (Windows),
`ru_maxrss` (elsewhere). Minari path selects `fork` where available, `spawn`
otherwise. Mathlib-free.

**Spec:** V4 P2 final (research repo). `requirements.lock` freezes 80 packages.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this work, please cite:

> Attri, K. (2026). *woulda-coulda: replay reliability and off-policy
> evaluation harness with prospective gates.* GitHub:
> https://github.com/Archerkattri/woulda-coulda

## Contact

Maintainer: Krishi Attri — krishiattriwork@gmail.com
GitHub: [@Archerkattri](https://github.com/Archerkattri)
