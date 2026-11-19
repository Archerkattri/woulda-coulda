# FourRooms policy bank: OPE against the independent oracle (W2)

Status: **diagnostic, single seeded split.** The seven-split sensitivity study (`reports/fourrooms-ope-repetitions.md`) shows the ESS collapse is structural but the rank correlations are not stable across splits, so these values are one draw and are not a coverage or ranking guarantee. The oracle values *do* carry Monte Carlo intervals.

- dataset `D4RL/minigrid/fourrooms-random-v0` (`579acffbdc615f05...`)
- split sha256 `e874967ffa92b263...`; final episodes 3392; nuisance episodes 6782 (dev+select)
- oracle: 5000 rollouts per policy, seeds from 20261111, common random numbers, paired max-statistic bootstrap, 2000 reps, 95%
- simulator: minigrid 2.3.1, gymnasium 1.4.0
- bank source sha256 `6e09543f88435152...`

## Oracle values and simultaneous intervals

| policy | oracle | 95% simultaneous CI | ESS (PDIS) | max weight |
|---|---:|---|---:|---:|
| uniform | 0.0188 | [0.0140, 0.0235] | 3392.00 | 1.0000 |
| goal_seek | 0.2934 | [0.2757, 0.3111] | 1.35 | 6.7000 |
| goal_seek_noisy | 0.3026 | [0.2854, 0.3198] | 4.62 | 7.8045 |
| perturbed_goal_seek | 0.0839 | [0.0738, 0.0940] | 1.12 | 6.7000 |
| wall_follow_left | 0.0229 | [0.0171, 0.0286] | 1.11 | 0.0500 |
| wall_follow_right | 0.0229 | [0.0171, 0.0286] | 1.00 | 6.7000 |
| sweeper | 0.1117 | [0.1000, 0.1234] | 1.11 | 6.7000 |
| sweeper_noisy | 0.1116 | [0.1003, 0.1229] | 1.68 | 5.8000 |
| near_behavior | 0.1943 | [0.1805, 0.2080] | 11.61 | 56.6939 |

Distinguishable pairs: **32/36 (0.889)**, against the 0.20 prerequisite. Critical value 2.999. Indistinguishable pairs: `uniform`/`wall_follow_left`; `uniform`/`wall_follow_right`; `wall_follow_left`/`wall_follow_right`; `sweeper`/`sweeper_noisy`.

## OPE estimates on the final split

| policy | DM | PDIS | DR | SNDR | DR - oracle | PDIS - oracle |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 0.0063 | 0.0168 | 0.0166 | 0.0166 | -0.0021 | -0.0020 |
| goal_seek | 0.0066 | 0.0023 | -0.9958 | 0.0192 | -1.2893 | -0.2911 |
| goal_seek_noisy | 0.0066 | 0.0063 | -0.3365 | 0.0402 | -0.6391 | -0.2963 |
| perturbed_goal_seek | 0.0063 | 0.0021 | 0.0101 | 0.0102 | -0.0739 | -0.0819 |
| wall_follow_left | 0.0065 | 1.5e-05 | -1.0056 | 0.0169 | -1.0285 | -0.0229 |
| wall_follow_right | 0.0062 | 0.0020 | 0.0045 | 0.0012 | -0.0184 | -0.0209 |
| sweeper | 0.0073 | 0.0021 | 0.0150 | 0.0168 | -0.0967 | -0.1096 |
| sweeper_noisy | 0.0072 | 0.0022 | 0.0142 | 0.0336 | -0.0974 | -0.1094 |
| near_behavior | 0.0064 | 0.0649 | 0.0954 | 0.1244 | -0.0989 | -0.1293 |

Spearman rank correlation with the oracle: DM 0.567, PDIS 0.400, DR -0.083, SNDR 0.683.

Oracle-best policy `goal_seek_noisy`; DR-best `near_behavior` (regret 0.1084); DM-best `sweeper` (regret 0.1909).

## Plumbing check

Evaluating `uniform` recovers the behaviour policy itself, so its PDIS value must equal the empirical final-split mean return. Measured PDIS `uniform` = 0.0168, empirical mean = 0.0168; the oracle's independent estimate is 0.0188 with a simultaneous half-width of 0.0048. The three agree within Monte Carlo error, so the estimator plumbing and the oracle are measuring the same quantity.

## Overlap diagnostics: why the estimators break

The logged behaviour is uniform (`pscore = 1/7`). Every bank member but `uniform` puts most of its mass on one action per state, so a 100-step trajectory weight is a product of 100 per-step ratios: about 7 on a base action and about epsilon otherwise (epsilon is 0.05, 0.2 or 0.7 depending on the member). The measured distribution:

| policy | ESS | median weight | 99th pct | max weight | length at max | per-decision max |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 3392.00 | 1.0000 | 1.0000 | 1.0000 | 100 | 1.0000 |
| goal_seek | 1.35 | 4.7e-101 | 3.5e-30 | 6.7000 | 1 | 606,071 |
| goal_seek_noisy | 4.62 | 3.8e-50 | 6.0e-14 | 7.8045 | 5 | 220,798 |
| perturbed_goal_seek | 1.12 | 4.7e-101 | 9.1e-32 | 6.7000 | 1 | 2,015 |
| wall_follow_left | 1.11 | 4.7e-101 | 1.1e-37 | 0.0500 | 1 | 606,071 |
| wall_follow_right | 1.00 | 4.7e-101 | 4.4e-35 | 6.7000 | 1 | 2,015 |
| sweeper | 1.11 | 4.7e-101 | 1.8e-31 | 6.7000 | 1 | 2,015 |
| sweeper_noisy | 1.68 | 3.8e-50 | 5.0e-16 | 5.8000 | 1 | 1,132 |
| near_behavior | 11.61 | 8.7e-08 | 0.7876 | 56.6939 | 12 | 1,349 |

Only `uniform` keeps all 3392 trajectories. Members keeping at least 1% of the sample: `uniform`. Members with an ESS below 2: `goal_seek`, `perturbed_goal_seek`, `wall_follow_left`, `wall_follow_right`, `sweeper`, `sweeper_noisy`. For those, PDIS is a one-trajectory estimate and its standard error is not meaningfully estimable from this sample.

Two details are worth recording because they are easy to misread:

1. The largest full-episode weight is small in absolute terms (56.6939), not astronomically large. A weight is a product over steps of the per-step ratio: about 7 on a base action and about epsilon otherwise. With the 0.05 floor that is 6.7 and 0.05, so a 100-step weight is 10^(2.13k - 130) where k counts base-action matches; uniform logging gives k around 14, i.e. about 1e-100, and staying above 1e-10 needs k at least 57. The overall maximum belongs to `near_behavior`, whose 0.7 floor decays far more slowly (2.8 and 0.7 per step), and even there it comes from a 12-step episode rather than a 100-step one. So the failure mode here is weight *collapse*, not weight explosion.
2. DR nevertheless produces estimates far outside the feasible return range: DR is -1.0056 for `wall_follow_left`. That is not a paradox. DR uses per-decision cumulative weights, whose largest partial product reaches 606,071 inside a single episode; one late-step term then dominates the sum and can flip its sign, because the residual `r - Qhat` equals `-Qhat` on the 99.97% of steps that carry no reward. A negative policy value is outside [0, 1] and is a direct symptom, not a modelling subtlety.

## What this does and does not establish

- Establishes: the simulator reproduces the logged environment exactly under replay; the bank's oracle values are separated for 32/36 pairs; the overlap cliff is measured per member, and the DR breakdown is explained by the per-decision weight, not by the Q-hat.
- Does not establish: that OPE can rank this bank. The best measured rank correlation is SNDR at 0.683 and DR is at or below zero (-0.083), on nine policies, one split, one seed. That is a null result for the gate, not a passing one.
- Does not establish: that the OPE numbers are stable across datasets, logging policies or horizons. The seven-split study varies only the split, so it bounds split-to-split noise, not sampling error. It also does not establish that the bank is optimal or complete, or that a different estimator family would fail the same way.

The honest reading is that the bank is informative (the oracle separates it) but not estimable from uniform behaviour at a 100-step horizon. The next instrument is a regime where it is: a shorter horizon, behaviour-aware logging, or a bank whose members stay near the behaviour policy.

The first of those three is priced in `reports/fourrooms-overlap-horizon.md`: no member keeps 1% of the sample past H=2 except `near_behavior` (H=15), and none but `near_behavior` reaches 10% past H=1. A shorter horizon therefore means the first one to three decisions of an episode, not the episode return measured here.

Behaviour-aware logging is now measured rather than assumed. `reports/fourrooms-behaviour-logging-pilot.md` runs every bank member as its own logger and an equal-weight mixture over the bank. The mixture reaches only 3.8% ESS on its best member (0.3% on full-length episodes), while the bank's nested fallback pairs (`goal_seek`/`wall_follow_left`, `perturbed_goal_seek`/`wall_follow_right`) are mutually estimable at 0.64-0.67. The single-dataset form therefore does not make the bank estimable, and the protocol choice is reopened.
