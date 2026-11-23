# How uncertain is the gate's estimate?

Status: **diagnostic.** It measures the IS component's sampling error. It cannot change the gate verdict.

- dataset sha256 `ab6b2d7ef65fc4fcb9ee9f8fe364534d606995949baa7739bd4e931482fb7f9a` (verified before analysis)
- 5000 episodes per log, 1000 bootstrap reps, episodes within each log, with replacement, preserving n per logger
- estimator: pooled episode-level SNIS difference (the IS component, not SNDR)

| pair | difference | bootstrap SE | bootstrap 95% | oracle | error | error / SE | oracle inside CI |
|---|---:|---:|---|---:|---:|---:|---|
| `goal_seek/wall_follow_left` | 0.1749 | 0.0037 | [0.1678, 0.1824] | 0.2706 | -0.0956 | -25.9 | no |
| `perturbed_goal_seek/wall_follow_right` | 0.0388 | 0.0038 | [0.0325, 0.0471] | 0.0611 | -0.0222 | -5.8 | no |

## Reading

**The IS component's shortfall is bias.** The oracle lies outside the bootstrap interval for every pair: the estimate is precise and wrong, so a rule widened for estimator uncertainty would still fail and the protocol is the binding constraint.

SNDR's shortfall is smaller (0.025 and 0.015, or 4.4 and 4.2 oracle SEs) and its own sampling error is **not** measured here: a valid SNDR bootstrap would have to refit the Q-hat in every resample. The honest statement is narrower for SNDR than for the IS component: its miss is several oracle SEs, and its own SE would have to be implausibly large to absorb it.

The question this settles: is the gate's shortfall bias or variance? A wide interval that contains the oracle means the shortfall is within the estimator's own noise; an interval that excludes it means the estimator is precise but wrong.

## Caveats

- This is the IS component, not SNDR. The Q-hat baseline usually reduces variance, so this is not an upper bound on SNDR's error.
- A bootstrap cannot invent unseen episodes, so with heavy-tailed weights it understates uncertainty. Read the SE as a lower bound.
- The gate rule compares a point estimate to a fixed interval, so nothing here reopens the verdict.
