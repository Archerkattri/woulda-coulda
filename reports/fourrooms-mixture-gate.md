# W2 gate on the mixture logger: a verdict under the ratified rule

Status: **the gate, run once on the preregistered mixture logs.** The acceptance rule was ratified by the owner on 28 November 2026, so this is reported as a verdict under that rule, not as provisional. It is a partial order on two pairs, not a ranking of the nine-member bank.

- 5000 episodes per log, one mixture log per pair, seed `21000000`
- logger `mu = alpha*pi_A + (1-alpha)*pi_B per declared pair` with alpha 0.7 (section 5h grid rule, fixed before generation)
- dataset sha256 `e21b352fa0c1b7e6ca7d4cc39f07ab70f266561a8b43f85b19bdfa55d8d2b16c`
- gate estimator `sndr`; acceptance: sign matches the oracle and the estimate lies inside the oracle's simultaneous 95% interval; both pairs required
- Q-hat: Ridge reward-to-go, 2-fold cross-fitted by trajectory

## Data path (checked before any estimate)

| pair | target | ESS / n | pilot ESS / n | max weight |
|---|---|---:|---:|---:|
| `goal_seek/wall_follow_left` | `goal_seek` | 0.309 | 0.309 | 24.1 |
| `goal_seek/wall_follow_left` | `wall_follow_left` | 0.557 | 0.557 | 10.7 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.220 | 0.220 | 83.0 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.447 | 0.447 | 35.2 |

Each cell reproduces the pilot's recorded ESS at the same alpha and seed to 1e-9, so the gate is estimating from the trajectories the pilot measured.

## Estimated values

| pair | policy | DM | PDIS | DR | SNDR |
|---|---|---:|---:|---:|---:|
| `goal_seek`/`wall_follow_left` | `goal_seek` | 0.1293 | 0.3156 | 0.3195 | 0.3208 |
| `goal_seek`/`wall_follow_left` | `wall_follow_left` | 0.1087 | 0.0185 | 0.1901 | 0.1456 |
| `perturbed_goal_seek`/`wall_follow_right` | `perturbed_goal_seek` | 0.1325 | 0.0721 | 0.2131 | 0.2149 |
| `perturbed_goal_seek`/`wall_follow_right` | `wall_follow_right` | 0.1155 | 0.0209 | 0.0699 | 0.0570 |

## Pair differences and the gate

| pair | estimator | estimate | oracle | oracle 95% | sign | inside | passes |
|---|---|---:|---:|---|---|---|
| `goal_seek`/`wall_follow_left` | `dm` | 0.0207 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `pdis` | 0.2970 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `dr` | 0.1294 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `goal_seek`/`wall_follow_left` | `sndr` | 0.1752 | 0.2706 | [0.2533, 0.2879] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `dm` | 0.0171 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `pdis` | 0.0512 | 0.0611 | [0.0507, 0.0714] | yes | yes | **pass** |
| `perturbed_goal_seek`/`wall_follow_right` | `dr` | 0.1432 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |
| `perturbed_goal_seek`/`wall_follow_right` | `sndr` | 0.1579 | 0.0611 | [0.0507, 0.0714] | yes | no | fail |

## Verdict

- Gate estimator `sndr`: **FAIL**.
- By estimator: `dm` fail, `pdis` fail, `dr` fail, `sndr` fail.

## Reading

**The gate fails under the ratified rule.** At least one declared pair misses the oracle's sign or its interval with the predeclared estimator. The mixture logger fixed the data path, not the estimate, so the shortfall is not explained by overlap alone.

The mixture changes what the estimator is asked to do: neither target generated these logs, so both values are off-policy from the same data, with step-level ratios bounded by `max(1/alpha, 1/(1-alpha))`. That is a cleaner comparison than pooling two single-policy logs, and it is still not a ranking of the bank.

## What this does not establish

- Nothing about a nine-member ranking. Only the two declared pairs were logged.
- Nothing about the estimator's own uncertainty: the rule compares a point estimate to an oracle interval and does not test the OPE interval.
- Nothing about other alphas, seeds, horizons or loggers. The alpha and seeds were fixed before this run and are not to be changed on this dataset.
