# Why the gate failed: pooling dilutes the pair difference

Status: **diagnostic on a failed gate.** It explains the failure from the committed artifacts; it is not a gate result and it cannot turn a failure into a pass.

- gate dataset sha256 `ab6b2d7ef65fc4fcb9ee9f8fe364534d606995949baa7739bd4e931482fb7f9a`
- gate estimator `sndr`, gate pass: **no**

## Error against the oracle

| pair | estimator | estimate | oracle | error | error / oracle SE | sign | inside |
|---|---|---:|---:|---:|---:|---|---|
| `goal_seek/wall_follow_left` | `dm` | 0.0248 | 0.2706 | -0.2457 | -42.6 | yes | no |
| `goal_seek/wall_follow_left` | `pdis` | 0.1430 | 0.2706 | -0.1275 | -22.1 | yes | no |
| `goal_seek/wall_follow_left` | `dr` | 0.2218 | 0.2706 | -0.0488 | -8.5 | yes | no |
| `goal_seek/wall_follow_left` | `sndr` | 0.2453 | 0.2706 | -0.0253 | -4.4 | yes | no |
| `perturbed_goal_seek/wall_follow_right` | `dm` | 0.0061 | 0.0611 | -0.0549 | -15.9 | yes | no |
| `perturbed_goal_seek/wall_follow_right` | `pdis` | 0.0325 | 0.0611 | -0.0286 | -8.3 | yes | no |
| `perturbed_goal_seek/wall_follow_right` | `dr` | 0.0413 | 0.0611 | -0.0198 | -5.7 | yes | no |
| `perturbed_goal_seek/wall_follow_right` | `sndr` | 0.0466 | 0.0611 | -0.0145 | -4.2 | yes | no |

All eight cells have the right sign and all eight are below the oracle interval. Every error is one-signed, so this is not sampling noise around the truth: the difference is systematically too small. The size of the miss varies a lot by estimator. The predeclared gate estimator SNDR misses by 0.025 and 0.015 (4.4 and 4.2 oracle SEs); DR by 0.049 and 0.020 (8.5 and 5.7); PDIS and DM are far worse, DM by 0.246 and 0.055 (42.6 and 15.9). The Q-hat baseline is what keeps SNDR and DR close, and the gate's estimator choice was already the best of the four.

## Where the estimate comes from

Pooled PDIS -- the estimator without a Q-hat baseline -- is close to the equal-weight average of the two per-logger SNIS cells for the same policy. Both logs supply comparable normalising mass, so a log that says little about the target still carries about half the estimate.

| pair | policy | cells (left logger, right logger) | equal-weight average | pooled PDIS | residual | ESS / n |
|---|---|---|---:|---:|---:|---|
| `goal_seek/wall_follow_left` | `goal_seek` | 0.3082, 0.0252 | 0.1667 | 0.1622 | -0.0046 | 1.000, 0.639 |
| `goal_seek/wall_follow_left` | `wall_follow_left` | 0.0238, 0.0224 | 0.0231 | 0.0191 | -0.0040 | 0.106, 1.000 |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.0818, 0.0237 | 0.0527 | 0.0487 | -0.0040 | 1.000, 0.103 |
| `perturbed_goal_seek/wall_follow_right` | `wall_follow_right` | 0.0129, 0.0243 | 0.0186 | 0.0162 | -0.0024 | 0.633, 1.000 |

The residual is at most a few thousandths, so the pooled value is where the arithmetic says it should be: the fallback log's estimate of the goal-seeking policy is about 0.025 against a true 0.293, and it is not being down-weighted. SNDR is dragged less than PDIS because the Q-hat baseline corrects part of the IS dilution, but not enough.

## The informative-logger counterfactual (post hoc)

Both policies evaluated from the log of the pair member that reaches the goal. **This was chosen after the failure and is not a gate result.** It is here because it isolates the mechanism.

| pair | logger | difference | oracle | oracle 95% | inside |
|---|---|---:|---:|---|---|
| `goal_seek/wall_follow_left` | `goal_seek` | 0.2844 | 0.2706 | [0.2533, 0.2879] | yes |
| `perturbed_goal_seek/wall_follow_right` | `perturbed_goal_seek` | 0.0688 | 0.0611 | [0.0507, 0.0714] | yes |

Both pairs fall inside the oracle interval when the fallback log is not pooled in. That is consistent with the dilution reading, and it is not evidence that the protocol would pass: the counterfactual drops half the data and was selected after seeing the outcome.

## Reading

- The stack orders both pairs correctly: eight of eight signs match.
- The stack does not recover the size of either gap. Even the best estimator, SNDR, is 0.025 and 0.015 short (4.4 and 4.2 oracle SEs), and the miss is one-signed across all four estimators.
- The binding constraint at this sample size is the declared pooling, not the estimators' ability to order the members.
- No estimator passes, so this is not an estimator choice that could be swapped to rescue the gate.

## What would have to change (owner decision, none of it done here)

- More episodes per log. **Tested within range and it does not help.** `reports/fourrooms-dilution-scaling.md` recomputes the pooled difference at 500, 1,000, 2,000 and 5,000 episodes per log on this dataset: it is flat (0.176, 0.176, 0.179, 0.175 against an oracle 0.271 for the first pair; 0.034, 0.035, 0.041, 0.039 against 0.061 for the second). A modest increase in n is not the fix; beyond 5,000 is untested.
- A stratified normalisation that weights each log by how much it can say about the target. **Tested and it does not work either.** ESS-proportional weights, the textbook choice, leave the first pair 0.078 below the interval, because for the goal-seeking target they give the fallback log 39% of the weight while the pair tolerates at most 11.1% (`reports/fourrooms-weighting-bounds.md`).
- Or an acceptance rule that accounts for the estimator's own sampling error. This was measured and it does not help: the pooled IS difference has a bootstrap SE of 0.0037 and 0.0038, and the oracle lies 26 and 6 standard errors away (`reports/fourrooms-gate-uncertainty.md`). The estimate is precise and wrong, so widening the rule for variance would still fail.

## What this does not establish

- Not that the estimators are broken. Signs are right and SNDR is within 0.025 of the truth.
- Not a ranking of the bank, and nothing about the other seven members.
- Not that more data fixes it, and not that the counterfactual protocol would pass a re-run.
