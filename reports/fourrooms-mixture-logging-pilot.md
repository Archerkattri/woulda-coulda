# Mixture-logging pilot: can a per-pair behaviour mixture clear the ESS check?

Status: **feasibility pilot.** Weights, ESS and coverage only. No return, no SNIS, no pair difference, no gate. A pass here does not pass the gate; it only says the data path is worth a preregistered run.

- simulator `MiniGrid-FourRooms-v0`, minigrid 2.3.1, gymnasium 1.0.0, horizon 100
- logger `mu = alpha*pi_A + (1-alpha)*pi_B per declared pair`, alpha grid [0.3, 0.5, 0.6, 0.7, 0.8]
- 5000 episodes per log; grid seed 21000000, confirmation seeds [21001000, 21002000] (declared, not searched)
- step bound: pi_i/mu <= max(1/alpha, 1/(1-alpha)) at every step, depending on which member is the target; none: the episode ratio is a product over up to 100 steps, so ESS is measured, not implied

## Grid at the declared seed

| alpha | pair | target | ESS / n | success rate | max weight | mean weight | max step ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | `goal_seek/wall_follow_left` | `goal_seek` | 0.004 | 0.286 | 1236.8 | 1.153 | 3.276 |
| 0.3 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.031 | 0.286 | 285.9 | 0.773 | 1.424 |
| 0.3 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.559 | 0.266 | 10.7 | 0.660 | 3.276 |
| 0.3 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.218 | 0.266 | 69.5 | 0.727 | 1.424 |
| 0.5 | `goal_seek/wall_follow_left` | `goal_seek` | 0.046 | 0.327 | 241.2 | 1.052 | 1.985 |
| 0.5 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.475 | 0.327 | 30.8 | 0.685 | 1.985 |
| 0.5 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.280 | 0.314 | 30.8 | 0.717 | 1.985 |
| 0.5 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.150 | 0.314 | 110.2 | 0.701 | 1.985 |
| 0.6 | `goal_seek/wall_follow_left` | `goal_seek` | 0.176 | 0.336 | 57.2 | 0.960 | 1.658 |
| 0.6 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.363 | 0.336 | 37.4 | 0.683 | 2.472 |
| 0.6 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.039 | 0.322 | 166.1 | 0.827 | 1.658 |
| 0.6 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.497 | 0.322 | 15.1 | 0.685 | 2.472 |
| 0.7 | `goal_seek/wall_follow_left` | `goal_seek` | 0.309 | 0.345 | 24.1 | 0.997 | 1.424 |
| 0.7 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.557 | 0.345 | 10.7 | 0.668 | 3.276 |
| 0.7 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.220 | 0.325 | 83.0 | 0.750 | 1.424 |
| 0.7 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.447 | 0.325 | 35.2 | 0.675 | 3.276 |
| 0.8 | `goal_seek/wall_follow_left` | `goal_seek` | 0.578 | 0.348 | 9.1 | 1.000 | 1.248 |
| 0.8 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.139 | 0.348 | 114.4 | 0.684 | 4.855 |
| 0.8 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.003 | 0.330 | 1483.6 | 1.159 | 1.248 |
| 0.8 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.414 | 0.330 | 23.6 | 0.678 | 4.855 |

## Selection

Rule fixed before generation: smallest alpha in the grid with ESS / n >= 0.10 in all four cells at seed 21000000.

| alpha | worst ESS / n | clears |
|---:|---:|---|
| 0.3 | 0.004 | no |
| 0.5 | 0.046 | no |
| 0.6 | 0.039 | no |
| 0.7 | 0.220 | yes |
| 0.8 | 0.003 | no |

Selected alpha: **0.7**. Confirmation on the two further declared seeds:

| alpha | seed | pair | target | ESS / n | success rate |
|---:|---|---|---:|---:|---:|
| 0.7 | 21001000 | `goal_seek/wall_follow_left` | `goal_seek` | 0.349 | 0.346 |
| 0.7 | 21001000 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.545 | 0.346 |
| 0.7 | 21001000 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.573 | 0.324 |
| 0.7 | 21001000 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.347 | 0.324 |
| 0.7 | 21002000 | `goal_seek/wall_follow_left` | `goal_seek` | 0.316 | 0.342 |
| 0.7 | 21002000 | `goal_seek/wall_follow_left` | `wall_follow_left` | 0.414 | 0.342 |
| 0.7 | 21002000 | `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.445 | 0.320 |
| 0.7 | 21002000 | `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.518 | 0.320 |

## Reading

The per-step ratio stays inside its own ceiling `max(1/alpha, 1/(1-alpha))` in every cell (tightest cell at 99.3% of its bound). At the selected alpha that is nearly saturated, which is expected rather than alarming: when the other component's probability vanishes at a step the ratio equals the bound, so this is a correctness check on the mixture arithmetic, not a safety margin.

Every log contains successful episodes (success rate 0.266-0.348), because half of each pair's episodes are driven by each member. That is the trajectory mass the fallback-only log did not have. The question this pilot settles is whether that coverage can be had without the weights collapsing.


Yes, at alpha = 0.7: the worst grid cell is 0.220, and the confirmation seeds all clear the 0.10 threshold (0.316-0.573). That makes the design worth a preregistered run, not a gate result.

Two limits on that pass are visible in the table. First, it is not monotone in alpha: 0.3, 0.5, 0.6 and 0.8 each fail at least one cell, and the failures are target-specific tail events (the same cell collapses at 0.5 and 0.8 for different members), so alpha = 0.7 is a workable region at these seeds rather than a smooth margin. Second, ESS health is necessary but demonstrably not sufficient: the declared single-policy logs cleared this same 0.10 check in all four cells (0.103-0.639) and the gate still failed, because a healthy weight distribution says nothing about whether the returns attached to the high-weight episodes belong to the target. What the mixture changes is that mass, not the ESS statistic; only a value estimate can test whether it helped.

The panel also shows why the small smoke run was misleading: ESS falls as the tail appears with n. Any future alpha choice must be made at the protocol's own size, which is what this grid does.

## What this does not establish

- Nothing about whether the gate would pass. No estimator was computed, and the check this pilot passes is one the failed design also passed (ESS / n 0.103-0.639 in all four declared cells).
- Nothing about the other seven bank members; only the two declared pairs are logged.
- Nothing about alphas outside the grid, and the grid was not extended after seeing these cells.
- The success rate is a trajectory fact, not a value: it counts terminations in the goal, not rewards.
