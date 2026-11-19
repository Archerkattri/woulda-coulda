# Can behaviour-aware logging make the W2 bank estimable at H=100?

Status: **diagnostic pilot. No selector comparison, no gate decision.** It tests the premise of the 18 November protocol choice before any new dataset is generated.

- simulator `MiniGrid-FourRooms-v0`, minigrid 2.3.1, gymnasium 1.0.0, horizon 100
- 500 episodes per logger, reset seed `20261118 + index`, action RNG `20365847`
- bank source sha256 `6e09543f88435152...`

## What is measured

Each logger is run in the pinned simulator. For every bank member the full-episode importance weight is the product of the exact per-step ratios `pi_target(a|s) / pi_logger(a|s)` over the episode's actual length (early termination included, as in the OPE study). ESS is `(sum w)^2 / sum w^2`, computed in log space so underflow cannot mask the result. The table is `log10(ESS / n)`: `0` means every trajectory is retained, `-1` means 10%, `-2` means 1%. The 10% acceptance threshold is the `-1` column.

Two logger sets are tested. The first is every bank member itself: for member `m`, this is the closest possible behaviour-aware logging policy, because any other logger must differ from `m` more. The second is an equal-weight mixture over the bank, which is the natural single-dataset version of the protocol.

| logger | `uniform` | `goal_seek` | `goal_seek_noisy` | `perturbed_goal_seek` | `wall_follow_left` | `wall_follow_right` | `sweeper` | `sweeper_noisy` | `near_behavior` | `bank_mixture` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 0.0 | -2.4 | -2.4 | -2.7 | -2.7 | -2.6 | -2.4 | -2.4 | -2.6 | -2.7 |
| `goal_seek` | -2.1 | 0.0 | -1.2 | -1.8 | -0.2 | -2.4 | -2.6 | -2.3 | -1.8 | -1.4 |
| `goal_seek_noisy` | -1.9 | -1.0 | 0.0 | -1.9 | -2.2 | -2.6 | -1.9 | -1.7 | -1.5 | -1.1 |
| `perturbed_goal_seek` | -2.4 | -1.7 | -1.8 | 0.0 | -2.7 | -0.2 | -1.7 | -1.7 | -2.0 | -1.8 |
| `wall_follow_left` | -2.7 | -0.2 | -1.4 | -2.7 | 0.0 | -2.7 | -2.7 | -2.7 | -2.7 | -2.5 |
| `wall_follow_right` | -2.7 | -2.4 | -2.4 | -0.2 | -2.7 | 0.0 | -2.2 | -2.4 | -2.7 | -2.3 |
| `sweeper` | -2.3 | -2.6 | -2.5 | -1.7 | -2.7 | -1.9 | 0.0 | -2.2 | -2.4 | -2.6 |
| `sweeper_noisy` | -2.4 | -1.9 | -1.8 | -2.4 | -2.7 | -2.5 | -1.5 | 0.0 | -2.0 | -2.3 |
| `near_behavior` | -1.8 | -2.2 | -2.5 | -2.7 | -2.4 | -2.6 | -2.7 | -2.6 | 0.0 | -2.1 |
| `bank_mixture` | -1.7 | -2.0 | -1.6 | -2.2 | -2.6 | -2.7 | -2.1 | -2.0 | -1.4 | 0.0 |

The diagonal is 1 by construction and is the pipeline check (1.000000 to 1.000000).

### Episode lengths

Early termination is part of the MDP, and it changes the overlap arithmetic: a policy that reaches the goal quickly contributes short weight products, while a policy that wanders contributes 100-step products. The full-length-only ESS is reported in the JSON and is much lower for the mixture; this table explains why.

| logger | mean length | median | full-length | terminated |
|---|---:|---:|---:|---:|
| `uniform` | 98.0 | 100 | 97.0% | 3.0% |
| `goal_seek` | 72.8 | 100 | 67.8% | 32.2% |
| `goal_seek_noisy` | 70.5 | 100 | 61.2% | 38.8% |
| `perturbed_goal_seek` | 92.5 | 100 | 87.6% | 12.4% |
| `wall_follow_left` | 98.1 | 100 | 97.6% | 2.4% |
| `wall_follow_right` | 97.7 | 100 | 96.8% | 3.2% |
| `sweeper` | 90.2 | 100 | 86.8% | 13.2% |
| `sweeper_noisy` | 90.7 | 100 | 85.6% | 14.4% |
| `near_behavior` | 82.7 | 100 | 72.0% | 28.0% |
| `bank_mixture` | 82.6 | 100 | 69.8% | 30.2% |

## What the matrix says

Of the 72 bank-logger to bank-target off-diagonal cells, 4 reach 10% ESS:

- `wall_follow_left` -> `goal_seek`: ESS / n = 0.670
- `goal_seek` -> `wall_follow_left`: ESS / n = 0.664
- `perturbed_goal_seek` -> `wall_follow_right`: ESS / n = 0.640
- `wall_follow_right` -> `perturbed_goal_seek`: ESS / n = 0.636

The best off-diagonal cell overall is `wall_follow_left` -> `goal_seek` at 0.670. The best bank-only cell is `wall_follow_left` -> `goal_seek` at 0.670.

The equal-weight mixture reaches at most 0.038 on any bank target (`near_behavior`), and 0.003 on full-length episodes only. It therefore fails the 10% criterion for every bank member, even though the bank contains pairs that pass it.

## Reading

The passing cells are structural, not lucky. `goal_seek` falls back to `wall_follow_left` when no goal is visible, and `perturbed_goal_seek` falls back to `wall_follow_right`; the two members in each pair therefore agree on exactly the states where the fallback runs. Conditional on a full-length episode (the goal was never reached), `goal_seek` and `wall_follow_left` are the same policy, which is why their full-length ESS is above 0.95 in one direction. Those pairs are genuinely mutually estimable.

A single equal-weight mixture cannot exploit that structure. For target `m`, the mixture puts weight `1/9` on `m`'s component, so wherever the members disagree the per-step ratio is at least about `1 / w_m`, and the other eight components dilute rather than help. The measured 3.8% (0.3% on full-length episodes) is that dilution. This is the same horizon arithmetic as `reports/fourrooms-overlap-horizon.md`, but with a sharper conclusion: behaviour-aware logging is not uniformly hopeless -- nested pairs survive -- while the single-dataset mixture is.

## Consequence for the protocol

The recorded criterion -- at least 10% ESS at H=100 for every bank member from one new dataset -- is not met by the equal-weight mixture, and the dilution argument says no reweighting of the same nine components will meet it for all nine: the weights must sum to one, and the non-overlapping members need most of the mass. The protocol decision needs reopening. The pilot measures three live shapes, without choosing between them:

- **Per-target logs with component labels.** Each member logs its own episodes; every member is then estimable on-policy (100% ESS). This keeps the horizon and the bank but removes the off-policy shift, so the gate tests estimator plumbing and ranking, not OPE under shift.
- **Pairwise or partial-order logs.** Use the nested pairs that pass (and any others a targeted logger can reach) and compare selectors only on pairs above the ESS threshold. This keeps a real off-policy problem but gives a partial order, not a ranking of all nine.
- **A shorter horizon.** At one to three steps the full bank is estimable from the existing uniform data, but the estimand becomes the first-H-step return and the oracle must be re-run for it.

What the pilot does not establish: it is one seed and one episode count, so the exact off-diagonal numbers are diagnostic; the conclusion is the order of magnitude, not the third digit. It tests the bank as frozen and does not search for a specially designed logger. It also does not test a redesigned bank or per-member logging with component labels.
