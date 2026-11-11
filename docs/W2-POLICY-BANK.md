# W2 policy bank and oracle: proposed design

Status: **proposal, not an implemented gate.** No policy values have been
estimated, no oracle has been run, and no owner decision has been taken. This
document turns the W2 gate ("build an informative policy bank and independent
oracle evaluations") into a concrete design plus the measured constraints that
shape it. The measurements are reproducible with
`scripts/inspect_fourrooms_dataset.py` and are recorded in
`reports/fourrooms-dataset-facts.md`.

## 1. What the logged data supports

Measured on `D4RL/minigrid/fourrooms-random-v0`, sha256
`579acffb...`: 10,174 episodes, 1,000,070 steps, seeded split 3,391/3,391/3,392.

| Property | Measurement | Consequence |
|---|---|---|
| Observation | 7x7x3 `uint8` image + direction 0-3 | Policies can read only a local view |
| Actions | 7, counts within 0.5% of uniform | Logged behaviour is the documented random policy; pscore 1/7 |
| Episode length | min 1, median 100, max 100 | Terminal and timeout cases both occur |
| Reward | 0.0315% of steps; `r = 1 - 0.9*t/100` at the goal step | Reward depends on step count, not the view alone |
| Reward events per episode | 9,859 with none, 315 with exactly one, none with more | Return is either 0 or `1 - 0.9*t/100` |
| Start views | 1,857 distinct; all final starts seen in dev+select | Start distribution is small and covered |
| Transition keys | 70,427 `(view, direction, action)`; 6,298 (8.9%) with >1 successor | The view is aliased: a tabular view model is not Markov |
| Final coverage | 89.9% of final keys seen in dev+select | A model-based oracle must extrapolate for ~10% |

Two design consequences follow immediately.

1. The four policies in `minari_ope` are stateless, so their true values are
   nearly identical on random starts. Replacing tie diagnostics cannot make
   that bank informative; the bank needs state-dependent policies.
2. An oracle built by tabular modelling of the 7x7 view would inherit the 8.9%
   ambiguity and the unseen 10%, and would share its training episodes with
   the OPE estimators. That is not the independent oracle W2 requires.

## 2. Oracle: required properties and options

The oracle must (a) match the logged reset/reward/wrapper/horizon semantics,
(b) be independent of the logged episodes used by the selectors, and (c) carry
Monte Carlo uncertainty into every comparison.

| Option | What it is | Verdict |
|---|---|---|
| A. Exact simulator | The pinned D4RL FourRooms environment, driven by each policy's action distribution, with fresh random starts | Preferred; only option that can support a W2 claim |
| B. Reconstructed model | Tabular or learned dynamics from the logged episodes | Not acceptable alone: aliased, step-dependent reward, and not independent of the selectors |
| C. No oracle | Report rank correlations only | Leaves W2 open; current state |

Option A needs the environment source pinned to the version that produced the
dataset. The validation protocol before any value is used:

1. Generate 10,000 episodes of the uniform-random policy in the simulator.
2. Compare with the logged random policy on: episode-length distribution
   (share at 100 steps), nonzero-reward rate (0.0315%), the reward-vs-step law,
   action marginals, direction marginals, and the number of distinct start
   views (1,857).
3. Accept only if every statistic lies inside a preregistered tolerance
   (e.g. each marginal within sampling error at 10,000 episodes, reward rate
   within its binomial interval).
4. Freeze the simulator revision and record it in the manifest.

If no matching simulator can be recovered, W2 stays open; substituting a model
or the logged data would make the oracle and the selector share evidence.

## 3. Policy bank (proposed)

Smoke bank (already implemented, kept for continuity): `uniform`,
`always_left`, `always_forward`, `always_done`.

Informative bank, all state-dependent on `(view, direction)` and all with an
explicit `pi(a|s)` so importance weights are exact:

- `goal_seek`: if the goal cell is visible, turn toward it and move; otherwise
  follow the wall on a fixed side.
- `wall_follower_left`, `wall_follower_right`: deterministic wall-following.
- `sweeper`: forward until blocked, turn, repeat (boustrophedon).
- `room_biased`: direction-biased walk with a fixed categorical preference.
- `goal_seek_noisy`: `0.9 * goal_seek + 0.1 * uniform`.
- `sweeper_noisy`: `0.9 * sweeper + 0.1 * uniform`.
- `perturbed_goal_seek`: `goal_seek` with the turn preference reversed (a
  deliberate suboptimal perturbation).
- `near_behavior`: `0.7 * uniform + 0.3 * goal_seek`, the stochastic
  near-behaviour member the plan asks for.

Every policy has a uniform floor of at least 0.05 (or is an explicit mixture),
so logged overlap is guaranteed and `pi(a|s)` is computable in closed form.
Deterministic-only policies are excluded from the primary bank because their
importance weights are zero wherever the logged action differs.

Freezing rules: bank membership, policy code hash, mixture weights and seeds
are fixed before any selector sees values. Adding a policy after seeing oracle
values is a new study, not a bank extension.

## 4. Splits, seeds and independence

- Episode roles: 60/20/20 train/selection/final over the seeded permutation;
  the current 1/3-1/3-1/3 split can be kept for continuity, but the plan's
  60/20/20 is the proposed default for the bank study.
- Oracle rollouts use collection seeds disjoint from every logged episode and
  from selector tuning; rollouts per policy are frozen in advance (start with
  5,000 and increase only by the preregistered precision rule).
- Nuisance models are fitted on train only, cross-fitted by episode for
  selection and final exactly as `policy_rank_corr` does today.
- No policy's oracle data is used to fit Q-hat or to choose the bank.

## 5. Acceptance statistics (proposed)

- Oracle value per policy: mean return over independent rollouts, with a
  one-sided or two-sided 95% interval from the rollout distribution.
- Simultaneous coverage across policies and pairs: max-statistic bootstrap
  over rollouts, or Bonferroni-adjusted Welch intervals; report which rule was
  used and why.
- Distinguishable pair: the simultaneous 95% interval for `v_i - v_j`
  excludes 0. The prerequisite check is the fraction of distinguishable pairs
  among all `k(k-1)/2`; W2 requires at least 20% before any selector
  comparison.
- Report, per regime: regret of the selected policy, OPE error against the
  oracle, interval coverage, tie fraction, ESS/weight diagnostics, abstention
  rate, episodes/rollouts, and CPU cost.

With a 3% hit rate a 5,000-rollout mean has standard error about 0.0024, so
the bank must contain policies whose values differ by substantially more than
0.005; the goal-seeking family is expected to clear that, the stateless family
is not.

## 6. What is blocked

- Exact environment source and its licence/data terms (owner/data maintainer).
- Logger semantics beyond the documented uniform behaviour (data owner).
- Platform promise: the simulator must run on the supported OS; the current
  replay stack is Windows-tested.
- Whether the bank study is in release scope at all (owner).

## 7. First implementation step

Pin the exact FourRooms environment, run the validation protocol in section 2,
and only then implement the bank and oracle. Until the simulator passes
validation, the honest W2 status is "prerequisite measured, oracle blocked",
not "policy bank in progress".
