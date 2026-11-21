# W2 pairwise logs: ESS and plumbing acceptance

Status: **pre-gate acceptance artifact.** No estimator comparison is reported here. It checks that the pairwise logs declared in `docs/W2-POLICY-BANK.md` section 5e are estimable before any OPE number is computed.

- simulator `MiniGrid-FourRooms-v0`, minigrid 2.3.1, gymnasium 1.0.0, horizon 100
- 5000 episodes per log, reset seed `21000000 + index` (common across loggers), action RNG `21007919`
- dataset sha256 `ab6b2d7ef65fc4fcb9ee9f8fe364534d606995949baa7739bd4e931482fb7f9a`
- declared pairs: `goal_seek`/`wall_follow_left`, `perturbed_goal_seek`/`wall_follow_right`

## Cells

Each row is one directed cell: episodes logged by `logger`, used to estimate `target`. ESS / n is the fraction of trajectories that carry the estimate; the 10% column is the protocol threshold. SNIS is the self-normalised importance-weighted mean return, reported as a diagnostic and not used by the gate.

| pair | logger | target | ESS / n | full-length ESS / n | SNIS | on-policy mean |
|---|---|---|---:|---:|---:|---:|
| `goal_seek/wall_follow_left` | `goal_seek` | `goal_seek` | 1.000 | 1.000 | 0.3082 | 0.3082 |
| `goal_seek/wall_follow_left` | `goal_seek` | `wall_follow_left` | 0.106 | 0.156 | 0.0238 | 0.3082 |
| `goal_seek/wall_follow_left` | `wall_follow_left` | `goal_seek` | 0.639 | 0.639 | 0.0252 | 0.0224 |
| `goal_seek/wall_follow_left` | `wall_follow_left` | `wall_follow_left` | 1.000 | 1.000 | 0.0224 | 0.0224 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | `perturbed_goal_seek` | 1.000 | 1.000 | 0.0818 | 0.0818 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | `wall_follow_right` | 0.633 | 0.715 | 0.0129 | 0.0818 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | `perturbed_goal_seek` | 0.103 | 0.642 | 0.0237 | 0.0243 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | `wall_follow_right` | 1.000 | 1.000 | 0.0243 | 0.0243 |

## Acceptance

- ESS at or above 0.10 in every directed cell: **pass** (minimum 0.103).
- Plumbing: with target equal to logger every weight is 1, so the weighted mean must equal the empirical mean. Maximum absolute error 0: **pass**.

## Reading

Both pairs are nested fallbacks: `goal_seek` behaves as `wall_follow_left` when no goal is visible, and `perturbed_goal_seek` as `wall_follow_right`. The overlap is structural rather than a property of these particular seeds.

The margin is thin, and it is a property of the realised sample. The weakest cell is `wall_follow_right` -> `perturbed_goal_seek` at ESS / n = 0.103, about 514 of 5000 episodes, and the largest single weight in any cell is 134. Because ESS divides by the sum of squared weights, one such episode can hold most of the sum of squares. The 500-episode pilot (`reports/fourrooms-behaviour-logging-pilot.md`) measured 0.664 for `goal_seek` -> `wall_follow_left`; this 5,000-episode run measures 0.106 for the same direction. `reports/fourrooms-pairwise-stability.md` repeats the generation at six seeds and finds the same mechanism: typical cells near 0.63, with a collapse driven by a single episode at one seed.

The declared dataset is still usable -- 514 effective episodes is enough to estimate a pair difference -- but the check is noisy, and a different seed could fail it. The seed was declared before generation, so this result stands as measured; no seed may be chosen after seeing the check.

The acceptance check is deliberately about the *data path*, not about the estimator. It says the four directed cells retain enough trajectories to be used, and that the weights reproduce the logged policy's own mean exactly. It says nothing about whether OPE ranks the pair correctly; that is the gate, and it is not run here.

## What this does not establish

- Nothing about the other five bank members. They are outside the declared pair set, and no table here ranks all nine.
- Nothing about OPE accuracy. SNIS is reported for plumbing, not as an estimate of the pair difference.
- Nothing about stability across seeds: `reports/fourrooms-pairwise-stability.md` measures that, and the answer is that the check is not stable.
- A pass here is a lower bound on difficulty: the pairs are the easy nested cases, not a representative sample of the bank.
