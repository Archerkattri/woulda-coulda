# W2 OPE: split sensitivity of the null result

Status: **split-sensitivity diagnostic.** The same four estimators are recomputed on several seeded whole-episode splits of one fixed logged dataset. It is not a sampling-distribution study (the data do not change, only the split) and it is not a W2 pass. The ESS collapse holds in all 7 splits; the rank correlations do not: SNDR clears the 0.8 gate in 2 of 7 splits and falls to 0.483 in another.

- dataset `D4RL/minigrid/fourrooms-random-v0` (`579acffbdc615f05...`)
- 7 seeded splits: 7, 20261101, 20261102, 20261103, 20261104, 20261105, 20261106; canonical seed 7 first
- 3392 final / 6782 nuisance episodes per split; Q-hat refitted on each split's dev+select
- oracle `reports/fourrooms-oracle.json`, fixed across splits, critical value 2.999

## Checks that had to hold

- Uniform PDIS equals the empirical final-split mean on every split; largest absolute error 0.00e+00.
- The canonical seed reproduces the committed single-split report; largest discrepancy 0.00e+00 (values and ESS), so the two reports describe the same computation.

## Effective sample size per split

Full-episode ESS under uniform logging. A ranking claim needs at least tens of trajectories; 1.0 means a single trajectory carries the estimate.

| policy | eps | mean | min | max | max over splits |
|---|---:|---:|---:|---:|---:|
| `uniform` | 1.0 | 3392.00 | 3392.00 | 3392.00 | 3392.00 |
| `goal_seek` | 0.05 | 2.04 | 1.35 | 3.07 | 3.07 |
| `goal_seek_noisy` | 0.2 | 3.38 | 1.20 | 4.62 | 4.62 |
| `perturbed_goal_seek` | 0.05 | 1.98 | 1.12 | 3.31 | 3.31 |
| `wall_follow_left` | 0.05 | 1.45 | 1.00 | 2.11 | 2.11 |
| `wall_follow_right` | 0.05 | 1.28 | 1.00 | 1.82 | 1.82 |
| `sweeper` | 0.05 | 1.97 | 1.11 | 3.31 | 3.31 |
| `sweeper_noisy` | 0.2 | 2.74 | 1.43 | 4.51 | 4.51 |
| `near_behavior` | 0.7 | 8.38 | 1.36 | 18.30 | 18.30 |

The best member anywhere is `near_behavior` (floor 0.7) at 18.30 trajectories in its best split. Every low- and mid-floor member stays at or below 4.62 in every one of the 7 splits, so the collapse is not a property of one draw.

## Estimator values across splits

Mean, standard deviation and range over the splits. `DR` outside [0, 1] is infeasible for a return; the count of splits where that happens is in the last column.

| policy | oracle | PDIS mean (sd) | DR mean (sd) | DM mean (sd) | DR min | splits with DR outside [0,1] |
|---|---:|---:|---:|---:|---:|---:|
| `uniform` | 0.0188 | 0.0176 (0.0008) | 0.017 (0.001) | 0.007 (0.000) | 0.016 | 0/7 |
| `goal_seek` | 0.2934 | 0.0182 (0.01) | -0.387 (0.548) | 0.007 (0.000) | -1.038 | 3/7 |
| `goal_seek_noisy` | 0.3026 | 0.0231 (0.01) | -0.108 (0.199) | 0.007 (0.000) | -0.337 | 3/7 |
| `perturbed_goal_seek` | 0.0839 | 0.00663 (0.007) | 0.015 (0.006) | 0.007 (0.000) | 0.005 | 0/7 |
| `wall_follow_left` | 0.0229 | 0.00376 (0.006) | -0.421 (0.531) | 0.007 (0.000) | -1.067 | 4/7 |
| `wall_follow_right` | 0.0229 | 0.00119 (0.001) | 0.008 (0.002) | 0.006 (0.000) | 0.004 | 0/7 |
| `sweeper` | 0.1117 | 0.00663 (0.007) | 0.015 (0.005) | 0.007 (0.000) | 0.008 | 0/7 |
| `sweeper_noisy` | 0.1116 | 0.00608 (0.005) | 0.016 (0.003) | 0.007 (0.000) | 0.013 | 0/7 |
| `near_behavior` | 0.1943 | 0.235 (0.2) | 0.215 (0.132) | 0.007 (0.000) | 0.095 | 0/7 |

The same instability appears in the values, not only in the ranks: PDIS for `near_behavior` ranges 0.0649-0.527 against an oracle value of 0.1943, and DR for `goal_seek` ranges -1.038 to +0.071.

## Rank correlation with the oracle

Spearman rho over the nine members against the fixed oracle values. The last column counts the splits at or above the 0.8 the W2 rank gate asks for.

| estimator | mean | sd | min | max | splits >= 0.8 |
|---|---:|---:|---:|---:|---:|
| DM | 0.576 | 0.046 | 0.517 | 0.633 | 0/7 |
| PDIS | 0.524 | 0.109 | 0.383 | 0.633 | 0/7 |
| DR | 0.364 | 0.426 | -0.167 | 0.817 | 1/7 |
| SNDR | 0.721 | 0.132 | 0.483 | 0.900 | 2/7 |

| seed | DM | PDIS | DR | SNDR | DR min |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.567 | 0.400 | -0.083 | 0.683 | -1.006 |
| 20261101 | 0.617 | 0.383 | 0.000 | 0.750 | -1.067 |
| 20261102 | 0.517 | 0.467 | -0.167 | 0.483 | -0.882 |
| 20261103 | 0.600 | 0.617 | 0.817 | 0.900 | 0.008 |
| 20261104 | 0.583 | 0.633 | 0.617 | 0.683 | 0.005 |
| 20261105 | 0.517 | 0.533 | 0.717 | 0.833 | 0.003 |
| 20261106 | 0.633 | 0.633 | 0.650 | 0.717 | -0.015 |

The rank correlations move far more across splits than the ESS does. SNDR is best on average (0.721) but ranges 0.483-0.900, clearing the 0.8 gate in 2 of 7 splits. DR ranges -0.167-0.817 (sd 0.426): its sign is split-dependent, the same instability as its infeasible values seen in the rank domain. The canonical split (seed 7) gives SNDR 0.683 and DR -0.083, a below-average draw for SNDR and a low one for DR, so a single split can say that the bank is not reliably rankable but not that it is unrankable.

DM needs its own warning. Its nine values span 0.00622-0.00776 (about 0.0015 in total) while the oracle values span 0.0188-0.3026. DM is not ranking policies; it is ranking third-decimal Q-hat differences, and its steady rho near 0.576 is a weak signal rather than a usable ranking.

## What this establishes

- The overlap collapse is structural: ESS for the low- and mid-floor members never exceeds 4.62 trajectories in all 7 splits, and the near-behaviour member never exceeds 18.30. No split makes the bank estimable at this horizon.
- DR's infeasibility is split-dependent, not universal: `goal_seek` negative in 3/7, `goal_seek_noisy` negative in 3/7, `wall_follow_left` negative in 4/7, most negative value -1.067. The single-split DR explosion is a real failure mode of this protocol, but whether a given split shows it varies, and a split without it does not make DR usable.
- No split supports a ranking claim, and no single split can price one: the best rho in any split is 0.900 (SNDR), but the same estimator falls to 0.483 elsewhere. With 7 splits the gate is shown to be unreliable, not to have a measured pass probability.
- Both estimator choices are stable and wrong. The DR-best member is `near_behavior` in every split, so the choice is stable and costs 0.108 in true return each time. The DM-best member is `sweeper` in every split, so the choice is stable and costs 0.191 in true return each time.

## What this does not establish

- It does not measure variance over datasets, logging policies or horizons; only the split varies. A different behaviour policy or horizon is a different experiment (see `reports/fourrooms-overlap-horizon.md` for the horizon).
- It does not test a different estimator family. That all four existing estimators fail the same way is evidence about this bank and this logging policy, not about OPE in general.
- The splits are not independent draws of the evaluation set in the statistical sense: they are permutations of the same 10,174 episodes, so the final sets overlap heavily across seeds. The study bounds split-to-split noise, not sampling error.
