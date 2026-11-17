# FourRooms overlap cliff as a function of horizon (W2)

Status: **logged-data diagnostic.** No oracle, no new rollouts, no estimator. It measures whether the current bank is estimable from uniform behaviour at horizons shorter than 100, and what that costs in estimand.

- dataset `D4RL/minigrid/fourrooms-random-v0` (`579acffbdc615f05...`)
- seeded final split, 3392 episodes, sha256 `e874967ffa92b263...`; **3290 full-length episodes used** (96.99%)
- behaviour: uniform, `pscore = 1/7`; weights are products of the first H per-step likelihood ratios

Only full-length episodes are used. MiniGrid ends an episode when the agent reaches the goal, so truncating at `min(H, length)` would give short *successful* episodes their whole-episode weight -- and those are the largest weights, so the effective sample size would be inflated by the few episodes that reached the goal early. Restricting to length 100 makes every weight a product of exactly H ratios.

## Effective sample size against horizon

Cells are ESS / n in percent, over the full-length episodes. 100% means every trajectory is retained; at 1% the estimate is carried by about 1% of them.

| policy | eps | H=1 | H=2 | H=3 | H=5 | H=8 | H=10 | H=15 | H=20 | H=50 | H=100 | largest H with ESS >= 1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 1.0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100 |
| `goal_seek` | 0.05 | 15.35 | 2.49 | 0.33 | 0.03 | 0.03 | 0.03 | 0.14 | 0.03 | 0.15 | 0.03 | 2 |
| `goal_seek_noisy` | 0.2 | 20.45 | 4.33 | 0.83 | 0.04 | 0.03 | 0.03 | 0.24 | 0.03 | 0.16 | 0.03 | 2 |
| `perturbed_goal_seek` | 0.05 | 15.02 | 2.07 | 0.24 | 0.16 | 0.27 | 0.17 | 0.07 | 0.10 | 0.03 | 0.03 | 2 |
| `wall_follow_left` | 0.05 | 15.38 | 2.52 | 0.36 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.12 | 0.03 | 2 |
| `wall_follow_right` | 0.05 | 15.50 | 2.17 | 0.30 | 0.21 | 0.03 | 0.20 | 0.07 | 0.13 | 0.03 | 0.03 | 2 |
| `sweeper` | 0.05 | 15.53 | 1.89 | 0.29 | 0.18 | 0.15 | 0.16 | 0.03 | 0.06 | 0.06 | 0.03 | 2 |
| `sweeper_noisy` | 0.2 | 20.61 | 3.76 | 0.75 | 0.34 | 0.27 | 0.19 | 0.05 | 0.08 | 0.07 | 0.03 | 2 |
| `near_behavior` | 0.7 | 65.03 | 42.02 | 28.71 | 7.26 | 0.45 | 1.22 | 4.13 | 0.36 | 0.38 | 0.07 | 15 |

ESS is not monotone in H. Once the weights are dominated by a handful of trajectories, the largest ones move between horizons and the column can rise again (e.g. `goal_seek` 0.03% at H=8, 0.14% at H=15, 0.03% at H=20). The trend, not any single cell, is the reading: the whole column stays under 1% after H=3 for every member but `near_behavior`.

## The cliff in numbers

At the full 100-step horizon **nothing in the bank is estimable from uniform behaviour**. The best member is `near_behavior` (floor 0.7) at 0.07% -- an effective sample of 2.2 out of 3290 trajectories -- and every low- and mid-floor member keeps 0.03%, about 1 trajectory. `uniform` is the behaviour policy itself, so its ESS is 100% at every horizon; it is the behaviour reference, not a member a selector would be choosing between. The horizons at which each group reaches 1% and 10% of the sample:

- 1% -- low floor (0.05): `goal_seek` H <= 2; `perturbed_goal_seek` H <= 2; `wall_follow_left` H <= 2; `wall_follow_right` H <= 2; `sweeper` H <= 2
- 1% -- mid floor (0.2): `goal_seek_noisy` H <= 2; `sweeper_noisy` H <= 2
- 1% -- near behaviour (0.7): `near_behavior` H <= 15
- 10% -- low floor (0.05): `goal_seek` H <= 1; `perturbed_goal_seek` H <= 1; `wall_follow_left` H <= 1; `wall_follow_right` H <= 1; `sweeper` H <= 1
- 10% -- mid floor (0.2): `goal_seek_noisy` H <= 1; `sweeper_noisy` H <= 1
- 10% -- near behaviour (0.7): `near_behavior` H <= 3

Even 1% is a weak bar for a ranking claim: it leaves a few dozen trajectories carrying the estimate. The 10% rows are the honest threshold, and they are reached only at horizons of one to three steps.

The reason is arithmetic. Under uniform logging the per-step log-ratio has mean -2.30 per step for a 0.05-floor member (the base action has ratio 6.70 and every other action has ratio 0.05), so the log weight drifts down by about 2.30 per step and only the upper tail of trajectories survives. At a 0.2 floor the drift is 1.13 per step and at 0.7 it is 0.16, which is why the ordering of the columns follows the floors.

## Sanity check on the ratios

For a fixed horizon with no termination selection the mean truncated weight must be 1. Over the first three steps the largest deviation from 1 is 0.421 (`perturbed_goal_seek` at H=3); 0.09% of episodes end within three steps, and those are the only source of that deviation. The mean then falls below 1 as H grows -- for `goal_seek` it is 8.69e-75 at H=100 -- because full-length episodes are far rarer under the evaluation policy than under uniform logging. That is the overlap problem seen from the other side, not a defect in the ratios: the estimator can only reweight the trajectories it was given.

## What this implies for the W2 protocol

A horizon short enough to make the low- and mid-floor members estimable is one or two steps: the first one or two decisions of a 100-step episode, not the episode return the gate is about. The 0.7-floor member lasts longer (1% up to H=15) but is just as unestimable at the full horizon. So "use a shorter horizon" is not a free fix, and this table prices it.

The alternatives are not equivalent either. A behaviour-aware logging policy does not rescue the near-deterministic members: wherever the evaluation policy is confident and the logger is not, the per-step ratio is still large, and 100 steps of large ratios still collapse. What would keep the 100-step estimand is a bank whose members are much closer to the behaviour than a 0.7 floor -- at 0.7 the full-horizon ESS is already below a tenth of a percent -- and such a bank is far less informative, so the oracle separation check has to be re-run for any replacement bank before the selector comparison.

None of this is a W2 pass. It narrows the protocol decision from three unquantified options to a measured trade-off.
