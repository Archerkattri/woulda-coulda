# Pairwise ESS: how much of the acceptance depends on the seed?

Status: **diagnostic on the data path.** No estimator is run. It asks whether the 10% ESS check that `reports/fourrooms-pairwise-logs.md` passes at 0.103 is a property of the design or of the seed.

- 500 episodes per log, 6 seeds: `20261118`, `21000000`, `21000500`, `21001000`, `21001500`, `21002000`
- the seed set is a fixed offset grid, not a random sample: the pilot seed, the declared gate seed, and four offsets. It shows that one configuration produces both regimes; it does not estimate the seed distribution.
- declared pairs: `goal_seek`/`wall_follow_left`, `perturbed_goal_seek`/`wall_follow_right`
- threshold ESS / n >= 0.10

## Per directed cell

`top-5 share` is the fraction of the sum of squared weights held by the five largest episodes. When it is close to 1, the ESS is governed by a handful of trajectories and the check is not a stable property of the design.

| pair | direction | seed | ESS / n | max weight | top-5 share | unit-weight fraction |
|---|---|---:|---:|---:|---:|---:|
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 20261118 | 0.652 | 1.5 | 0.015 | 0.65 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 20261118 | 0.652 | 1.5 | 0.015 | 0.65 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 20261118 | 0.628 | 1.6 | 0.016 | 0.63 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 20261118 | 0.634 | 1.6 | 0.016 | 0.63 |
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 21000000 | 0.668 | 1.5 | 0.015 | 0.67 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 21000000 | 0.666 | 1.5 | 0.015 | 0.67 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 21000000 | 0.638 | 1.6 | 0.016 | 0.64 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 21000000 | 0.635 | 1.6 | 0.016 | 0.63 |
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 21000500 | 0.631 | 1.6 | 0.016 | 0.63 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 21000500 | 0.624 | 1.6 | 0.016 | 0.62 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 21000500 | 0.622 | 1.6 | 0.016 | 0.62 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 21000500 | 0.612 | 1.6 | 0.016 | 0.61 |
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 21001000 | 0.606 | 1.6 | 0.016 | 0.61 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 21001000 | 0.609 | 1.6 | 0.016 | 0.61 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 21001000 | 0.602 | 1.7 | 0.017 | 0.60 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 21001000 | 0.606 | 1.6 | 0.016 | 0.61 |
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 21001500 | 0.626 | 1.6 | 0.016 | 0.63 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 21001500 | 0.622 | 1.6 | 0.016 | 0.62 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 21001500 | 0.622 | 1.6 | 0.016 | 0.62 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 21001500 | 0.616 | 1.6 | 0.016 | 0.62 |
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 21002000 | 0.642 | 1.6 | 0.016 | 0.64 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 21002000 | 0.648 | 1.5 | 0.015 | 0.65 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 21002000 | 0.628 | 1.6 | 0.016 | 0.63 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 21002000 | 0.022 | 150.9 | 0.311 | 0.62 |

## Across seeds

| pair | direction | min | median | max | cells below 10% |
|---|---|---:|---:|---:|---:|
| `goal_seek/wall_follow_left` | `goal_seek` -> `wall_follow_left` | 0.606 | 0.636 | 0.668 | 0 |
| `goal_seek/wall_follow_left` | `wall_follow_left` -> `goal_seek` | 0.609 | 0.636 | 0.666 | 0 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` -> `wall_follow_right` | 0.602 | 0.625 | 0.638 | 0 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` -> `perturbed_goal_seek` | 0.022 | 0.614 | 0.635 | 1 |

## Reading

Across 24 directed cells the median ESS / n is 0.627, the minimum is 0.022, the largest single weight is 151, and the number of cells below the threshold is 1.

The distribution is the point. Typical cells keep about two thirds of their episodes, which is why the pilot looked comfortable. Occasionally one episode draws a weight in the hundreds -- a run of steps where the target's base action is the logger's floor action -- and because ESS divides by the sum of squares, that episode alone removes most of the effective sample. The 5,000-episode run met the threshold at 0.103 for exactly this reason: one episode with weight 134 held about 85% of the sum of squares.

So the acceptance check is a property of the realised sample, not of the design. At 5,000 episodes the declared dataset passes and its effective sample (about 515 episodes) is usable for estimation. A re-run with different seeds could fail the same check by luck, and no re-run may be used to search for a passing seed: the seed is declared in advance and the result stands.

## What this does not establish

- It does not show the estimator is inaccurate. ESS is a variance diagnostic, not an error measurement; the gate's error is measured against the oracle separately.
- It does not justify weight truncation. Truncation would change the estimator and the estimand, and would need its own preregistration.
- It does not show the effect shrinks with more episodes. A heavy right tail can keep the ESS fraction low, or lower, as the sample grows; that is untested here.
