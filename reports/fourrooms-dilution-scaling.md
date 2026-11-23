# Does the dilution shrink with more episodes?

Status: **diagnostic.** It measures the trend inside the declared dataset. It cannot change the gate verdict, which stands as a failure under the proposed rule.

- dataset sha256 `ab6b2d7ef65fc4fcb9ee9f8fe364534d606995949baa7739bd4e931482fb7f9a` (verified against `reports/fourrooms-pairwise-logs.json` before analysis)
- sizes: 500, 1000, 2000, 5000 episodes per log, 5 seeded draws per size
- estimator: episode-level SNIS over the pooled episodes of both logs (the IS component of the gate)

## Pooled difference against the oracle

| pair | episodes / log | difference (mean) | sd over draws | min, max | oracle |
|---|---:|---:|---:|---|---:|
| `goal_seek/wall_follow_left` | 500 | 0.1759 | 0.0046 | 0.1706, 0.1831 | 0.2706 |
| `goal_seek/wall_follow_left` | 1000 | 0.1757 | 0.0090 | 0.1660, 0.1873 | 0.2706 |
| `goal_seek/wall_follow_left` | 2000 | 0.1786 | 0.0024 | 0.1756, 0.1821 | 0.2706 |
| `goal_seek/wall_follow_left` | 5000 | 0.1749 | 0.0000 | 0.1749, 0.1749 | 0.2706 |
| `perturbed_goal_seek/wall_follow_right` | 500 | 0.0339 | 0.0127 | 0.0187, 0.0483 | 0.0611 |
| `perturbed_goal_seek/wall_follow_right` | 1000 | 0.0348 | 0.0044 | 0.0282, 0.0380 | 0.0611 |
| `perturbed_goal_seek/wall_follow_right` | 2000 | 0.0408 | 0.0029 | 0.0366, 0.0446 | 0.0611 |
| `perturbed_goal_seek/wall_follow_right` | 5000 | 0.0388 | 0.0000 | 0.0388, 0.0388 | 0.0611 |

## Reading

Read each pair as a trend, not a point. If the mean difference moves toward the oracle as the logs grow, the estimate was still moving at 5,000 and more episodes plausibly helps. If it is flat across the range, more episodes would not fix the dilution within the observed range, and the protocol change would have to be structural.

The spread over draws is reported because a single subsample at a given size is noisy; the trend is only meaningful if it is larger than that spread. At the largest size the draws cover the whole log, so the spread there is zero by construction, not by stability.

## What this does not establish

- Not the gate estimator's trend: this is the IS component, not SNDR.
- Not an extrapolation beyond 5,000 episodes per log.
- Not a new gate result, and not a licence to re-run the gate with more episodes without a new preregistration.
