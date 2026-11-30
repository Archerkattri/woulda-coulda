# W2 policy bank and oracle: design and status

Status: **bank implemented, simulator validated, oracle run, data path
decided.** The bank lives in `src/woulda_coulda/policy_bank.py` (9 members,
exact `pi(a|s)`); the oracle is `scripts/run_w2_oracle.py`; the OPE comparison
is `scripts/run_w2_ope.py`. Results are in
`reports/fourrooms-policy-bank.md` and the simulator validation in
`reports/fourrooms-simulator-validation.md`. Two owner decisions are still
open (licensing terms, release scope) — see section 6. The owner first chose
behaviour-aware logging (section 5c); the pilot measured that its
single-dataset mixture fails the 10% ESS criterion (section 5d), so the owner
replaced it with pairwise/partial-order logs and a declared pair set (section
5e). The pairwise logs are generated and pass their pre-gate checks at a thin
margin (section 5f). Nothing here is a W2 pass: the gate's estimator
comparison has not been run.

The measured dataset constraints that shape the design are reproducible with
`scripts/inspect_fourrooms_dataset.py` and recorded in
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
dataset. That version is identified: the minari D4RL generation scripts pin
`minigrid==2.3.1` for this dataset, and the pinned environment is
`MiniGrid-FourRooms-v0` with `np.random.seed(42)` and
`env.action_space.sample()`.

### 2a. Validation actually used: exact replay

A distributional comparison was the original plan, but a stronger check is
available and was used instead. MiniGrid is deterministic given the reset seed
and the actions, and the generation script draws its reset seeds from a
`RandomState(42)` stream, one draw per episode. So the logged episode can be
*replayed*: reset the simulator with that seed, feed it the logged actions, and
compare the whole stream.

`scripts/export_fourrooms_replay_fixture.py` exports per-episode lengths,
actions and digests of the observation/direction/reward streams plus the
`RandomState(42)` seed stream; `scripts/validate_fourrooms_simulator.py` runs
the replay. Result: **60/60 checked episodes match exactly** on observations
(every 7x7x3 frame), directions, rewards and termination step. A first pass
with 5 episodes passed as well, and the fixture plumbing is tested at that
size.

One earlier measurement is superseded and should not be reused: a
"start-view support overlap" test reported 41.7% overlap (58.8% under dihedral
transforms) and was read as "the map differs". That reading was wrong. The
support of start views is large (~1,850 distinct views), so two independent
samples of that size overlap only partially by construction; the statistic was
never a valid equality test. The underlying discrepancy was the *action* RNG
differing across gymnasium versions, which exact replay removes.

Scope of the claim: the simulator reproduces the environment semantics for the
checked episodes. It does not validate dataset provenance, licensing, or the
behaviour-policy claim, and exact replay would not be available for a
stochastic environment without recorded seeds.

## 3. Policy bank (implemented)

`src/woulda_coulda/policy_bank.py`. Every member is a function of the
egocentric 7x7 view alone, so `pi(a|s)` is exact and can be evaluated both on
logged observations and in the simulator. The view geometry was verified
against the environment: the agent cell is `[3, 6]`, forward `[3, 5]`, left
`[2, 6]`, right `[4, 6]`, with the array indexed `[x, y]`.

The nine preregistered members, in bank order:

| Member | Base rule | Uniform floor |
|---|---|---|
| `uniform` | logged behaviour, 1/7 each | 1.0 |
| `goal_seek` | BFS to a visible goal, left-wall fallback | 0.05 |
| `goal_seek_noisy` | same base, noisier | 0.2 |
| `perturbed_goal_seek` | goal seek with turns reversed | 0.05 |
| `wall_follow_left` | turn left whenever the left cell is open, else forward, else right | 0.05 |
| `wall_follow_right` | mirror image | 0.05 |
| `sweeper` | forward until blocked, then turn | 0.05 |
| `sweeper_noisy` | same base, noisier | 0.2 |
| `near_behavior` | `0.7 * uniform + 0.3 * goal_seek` | 0.7 |

`pi(a|s) = (1 - eps) * 1{a = base(s)} + eps / 7`. `uniform` is kept as the
behaviour reference. `perturbed_goal_seek` is the deliberate suboptimal
control; `near_behavior` is the stochastic near-behaviour member the plan asks
for. The two `_noisy` members exist to give the bank a middle overlap regime
between the near-deterministic and the near-behaviour extremes.

One caveat on the two `wall_follow_*` members, measured after implementation:
a true hand-on-wall follower needs a turn-then-move primitive, and this bank
emits exactly one action per decision so that `pi(a|s)` stays a pure function
of the view. The implemented rule ("turn toward the open side, else forward")
therefore degenerates: in 50 simulated episodes it moves on only 6.5% of steps
and visits 7.2 distinct cells per episode, i.e. it spins in open space. The
name is kept because the bank is frozen and the oracle manifest records its
source hash, but the report describes them as memoryless turn-when-open rules
and treats them as degenerate controls, not as wall followers. `sweeper`
(forward whenever possible: 72.4% move rate, 36.1 cells/episode) is the
member that actually explores.

Two changes from the earlier proposal, both made before any oracle value was
seen: the floors moved from 0.1 to 0.05 (a 0.1 floor made the "noisy" and base
members identical in value at 200 episodes, so the bank had fewer distinct
members than it appeared to), and the member names follow the code.

Freezing rules: bank membership, policy code hash, mixture weights and seeds
are fixed before any selector sees values. The bank source sha256 is recorded
in the oracle manifest. Adding a policy after seeing oracle values is a new
study, not a bank extension.

Tests: `tests/test_policy_bank.py`, 15 cases — bank order and names, exact
distributions with the declared floor, BFS directions, no planning through
unseen cells, wall-follow rules, empirical sampling matching `pi(a|s)` to 0.01
over 20,000 draws, and the perturbation reversing turns.


## 4. Splits, seeds and independence

As implemented:

- Episodes: the existing seeded whole-episode permutation in thirds
  (dev/select/final), kept for continuity with `fourrooms-ope.md` and
  `fourrooms-validation.md` rather than switching to 60/20/20 mid-study. The
  digest is recorded in the report.
- Oracle rollouts use reset seeds `20261111 + i`, disjoint from the dataset's
  `RandomState(42)` seed stream (checked overlap 0 in the validation report),
  with common random numbers across policies.
- Q-hat is fitted on dev+select and applied to final; final never trains.
- No policy's oracle data is used to fit Q-hat or to choose the bank.

## 5. Acceptance statistics (as run)

- Oracle value per policy: mean undiscounted return over 5,000 independent
  rollouts with common random numbers across policies.
- Simultaneity: one paired max-statistic bootstrap over all 36 policy pairs
  (2,000 resamples, 95% quantile of the studentized maximum). Critical value
  **2.999**. Bonferroni was the alternative; the max-statistic rule was chosen
  because it exploits the strong positive dependence between paired policy
  differences and is uniformly tighter here.
- Distinguishable pair: `|v_i - v_j| > crit * se(v_i - v_j)`. The prerequisite
  is the fraction of distinguishable pairs among all `k(k-1)/2 = 36`; W2
  requires at least 20%.

Measured: **32/36 pairs distinguishable (0.889)**, so the bank is informative
under the preregistered rule. The four indistinguishable pairs are
`wall_follow_left` vs `wall_follow_right`, `sweeper` vs `sweeper_noisy`,
`uniform` vs `wall_follow_left`, and `uniform` vs `wall_follow_right` — i.e.
the degenerate spinners and the two `sweeper` mixtures, exactly the members
whose values coincide by construction.

| Policy | Oracle value | 95% simultaneous half-width |
|---|---:|---:|
| `goal_seek_noisy` | 0.3026 | 0.0172 |
| `goal_seek` | 0.2934 | 0.0177 |
| `near_behavior` | 0.1943 | 0.0137 |
| `sweeper` | 0.1117 | 0.0117 |
| `sweeper_noisy` | 0.1116 | 0.0113 |
| `perturbed_goal_seek` | 0.0839 | 0.0101 |
| `wall_follow_right` | 0.0229 | 0.0058 |
| `wall_follow_left` | 0.0229 | 0.0058 |
| `uniform` | 0.0188 | 0.0048 |

The earlier precision estimate was right in scale: with a ~3% hit rate the
5,000-rollout standard error is about 0.002, and the bank's members differ by
0.005 to 0.28, so the separation is limited by the bank, not by Monte Carlo
noise. Note the ordering is not the intuitive one — `goal_seek_noisy` (floor
0.2) beats `goal_seek` (floor 0.05), which is consistent with noise helping
the agent escape the left-turn fallback; the pair is distinguishable.

Per-regime reporting (regret, interval coverage, abstention) still belongs to
the selector comparison, which has not been run.

## 5a. The overlap cliff against horizon (16 November 2026)

The OPE null result says the bank is not estimable at the 100-step horizon. The
obvious remedy, "use a shorter horizon", hides a change of estimand, so it was
measured instead of asserted: `scripts/w2_overlap_horizon.py` reports the
effective sample size of the truncated weights at H = 1, 2, 3, 5, 8, 10, 15,
20, 50, 100 (`reports/fourrooms-overlap-horizon.md`). It uses logged data only —
no oracle, no rollouts, no estimator — and only the 3,290 full-length episodes,
because truncating at `min(H, length)` would hand short *successful* episodes
their whole-episode weight and inflate the ESS.

Measured, as ESS / n over those 3,290 trajectories:

- At H=100 nothing in the bank is estimable: the best member is
  `near_behavior` at 0.07% (2.2 trajectories), and every low- and mid-floor
  member keeps 0.03% — about one trajectory. `uniform` is 100% at every
  horizon because it *is* the behaviour policy.
- 1% of the sample is reached only at H <= 2 for all five 0.05-floor members
  and both 0.2-floor members, and at H <= 15 for `near_behavior`.
- 10%, the honest threshold for a ranking claim, is reached only at H = 1 for
  the low- and mid-floor members and H <= 3 for `near_behavior`.

The arithmetic is the floors. Under uniform logging the expected per-step
log-ratio is -2.30 for a 0.05 floor, -1.13 for 0.2 and -0.16 for 0.7, so a
100-step weight drifts by -230, -113 and -16 in log space and only the upper
tail of trajectories survives. ESS is not monotone in H (it is dominated by the
few largest weights), but the trend is unambiguous.

Consequence for the protocol: a horizon that makes this bank estimable is one
or two decisions long at the 1% bar, i.e. a different estimand from the episode
return the gate is about. Behaviour-aware logging does not fix the
near-deterministic members, and a bank close enough to the behaviour to survive
100 steps is much less informative, so its oracle separation would have to be
re-established. This is a priced trade-off, not a W2 pass.

## 5b. Split sensitivity of the OPE diagnostics (17 November 2026)

The OPE null result in `reports/fourrooms-policy-bank.md` is one seeded split
(seed 7). `scripts/w2_ope_repetitions.py` repeats the same four estimators on
seven seeded whole-episode permutations of the same logged dataset and records
every split (`reports/fourrooms-ope-repetitions.md`). Only the split varies —
the data, the oracle and the logging policy do not — so this bounds
split-to-split noise, not sampling error. The canonical seed reproduces the
committed report exactly (max discrepancy 0.0, same split digest).

- The ESS collapse is structural: in all seven splits no low- or mid-floor
  member exceeds 4.62 effective trajectories and `near_behavior` never exceeds
  18.30. No split makes the bank estimable at this horizon.
- The rank correlations are not stable. SNDR is best on average (0.721) but
  ranges 0.483–0.900 and clears the 0.8 gate in 2 of 7 splits; DR ranges
  −0.167–0.817 (sd 0.426) and clears it once. The seed-7 numbers (SNDR 0.683,
  DR −0.083) are a below-average and a low draw respectively.
- DR's infeasibility is split-dependent: `goal_seek` and `goal_seek_noisy` go
  negative in 3 of 7 splits, `wall_follow_left` in 4, with −1.067 the most
  negative value. The single-split explosion is a real failure mode, but not a
  universal one.
- DM is not ranking policies at all: its nine values span 0.0062–0.0078 while
  the oracle spans 0.0188–0.3026. Its steady rho near 0.58 is third-decimal
  Q-hat structure.
- Both estimator choices are stable and wrong: DR picks `near_behavior` in
  every split (regret 0.108) and DM picks `sweeper` (0.191).

The honest reading changes in one respect: the single-split report can say the
bank is not *reliably* rankable, but not that it is unrankable — SNDR clears
0.8 in two splits. Seven splits show the gate is unreliable; they do not
estimate the probability of clearing it, and they do not test a different
estimator family.

## 5c. Protocol decision: behaviour-aware logging (18 November 2026)

The owner chose behaviour-aware logging. Of the three priced regimes, it is the
only one that keeps both the 100-step return estimand and the frozen
nine-member bank:

- A second uniform dataset separates split noise from sampling error but leaves
  ESS at 0.03–0.07%, so it cannot make the bank estimable.
- A one-to-three-step horizon is estimable from the existing data but changes
  the estimand from episode return.
- A near-behaviour bank keeps the horizon but is far less informative, and the
  32/36 oracle separation would have to be re-established.

The protocol is now:

1. **Generate a new logged dataset** from a declared behaviour mixture over the
   frozen bank, recording exact per-step action probabilities. The pinned
   simulator is deterministic and replay-validated, so this is in-repo
   generation, not an external data request. The existing uniform dataset is
   retained unchanged for the diagnostics already reported.
2. **Fix the mixture before generation**: members, weights and any state
   dependence are declared in advance, and the logging policy's `pi(a|s)` must
   be exactly evaluable on logged views, as the bank members' are.
3. **Re-validate before any selector comparison.** At H=100 every bank member
   must reach at least 10% ESS — the honest threshold used in the horizon
   diagnostic — and the OPE plumbing check must reproduce the logging policy's
   own empirical mean. A member that misses the threshold means the mixture is
   revised and the check re-run; the bank and the oracle stay frozen.
4. **Re-run the seven-split sensitivity** on the new dataset. Section 5b's
   stability result (SNDR clears 0.8 in 2 of 7 splits) describes uniform
   logging and does not transfer.

Status: the decision is recorded, and no new logs exist yet. W2's measurement
therefore still fails on the current data, and no selector comparison is
reported from it. Section 5d tests the premise of this protocol, reopens the
choice, and section 5e records the replacement.

## 5d. Behaviour-aware logging pilot: the single-mixture form fails (19 November 2026)

Before generating a dataset, the strongest version of the question was
measured: if the logger *is* a bank member -- the closest possible
behaviour-aware choice for that member -- is any other member estimable at
horizon 100? `scripts/w2_behavior_logging_pilot.py` rolls out 500 episodes per
logger in the pinned simulator, computes the exact full-episode weight of every
bank member from the exact per-step ratios, and reports ESS / n. Two logger
sets are tested: each of the nine members, and an equal-weight mixture over the
bank (the natural single-dataset form of the decision). The diagonal is 1 by
construction and is the pipeline check.

Measured (`reports/fourrooms-behaviour-logging-pilot.md`, `.json`):

- **Four of the 72 bank-to-bank off-diagonal cells reach 10% ESS**, and all
  four are the bank's nested fallback pairs: `goal_seek` <-> `wall_follow_left`
  (0.664 and 0.670) and `perturbed_goal_seek` <-> `wall_follow_right` (0.640
  and 0.636). Conditional on a full-length episode, `goal_seek` ->
  `wall_follow_left` is 0.956, because when no goal is visible `goal_seek` *is*
  `wall_follow_left`.
- **The equal-weight mixture fails for every bank member.** Its best target is
  `near_behavior` at 3.76% ESS (0.33% on full-length episodes); the other eight
  are 0.2-2.4%. With nine components each member gets weight 1/9, so wherever
  the members disagree the per-step ratio is at least about `1/w_m`, and the
  other eight components dilute rather than help.
- **Early termination matters.** The all-episode ESS is more optimistic than
  the full-length-only ESS because successful policies produce short weight
  products. The mixture's 3.76% falls to 0.33% on full-length episodes. The
  gate's OPE study uses actual-length weights, so the all-episode column is the
  relevant one; the full-length column isolates the pure 100-step arithmetic.

Consequence: the criterion recorded in section 5c -- at least 10% ESS at H=100
for every bank member from one new dataset -- is not met by the mixture, and
the dilution argument says no reweighting of the same nine components will meet
it for all nine. The single-dataset form of behaviour-aware logging is
therefore not viable. The pilot does not choose the replacement; it prices
three live shapes:

1. **Per-target logs with component labels.** Each member logs its own
   episodes, so every member is estimable on-policy (100% ESS). Keeps the
   horizon and the bank, but removes the off-policy shift: the gate would test
   estimator plumbing and ranking, not OPE under shift.
2. **Pairwise or partial-order logs.** Use the nested pairs that pass (and any
   others a targeted logger can reach) and compare selectors only on pairs
   above the ESS threshold. Keeps a real off-policy problem but yields a
   partial order, not a ranking of all nine.
3. **A shorter horizon.** At one to three steps the full bank is estimable from
   the existing uniform data, but the estimand becomes the first-H-step return
   and the oracle must be re-run for it (and its separation re-checked).

Status: the decision was reopened; no new dataset has been generated, and no
selector comparison is reported. The pilot is simulator-only and uses no
oracle values. Section 5e records the owner's replacement choice.

## 5e. Protocol decision: pairwise/partial-order logs (19 November 2026)

The owner chose the pairwise/partial-order form. It keeps the 100-step return
estimand, the frozen nine-member bank and the existing oracle, and it retains a
genuine off-policy shift. It accepts a narrower claim: the gate is about whether
the OPE stack orders specific *pairs* correctly, not whether it ranks all nine
members.

What is now fixed:

1. **Data path.** For each declared pair `(A, B)` two datasets are generated in
   the pinned simulator: one logged by `A` and one logged by `B`, each with
   exact per-step `pi(a|s)`. Every member of the pair is estimated from both
   logs, so each pair contributes four directed cells. This replaces the
   single-dataset mixture of section 5c; the existing uniform dataset is
   retained unchanged for the diagnostics already reported.
2. **Pair set, declared before generation.** The two symmetric pairs the pilot
   measured above 10% ESS: `goal_seek`/`wall_follow_left` and
   `perturbed_goal_seek`/`wall_follow_right`. The set is chosen by the ESS
   criterion alone, and the pilot that measured it used no oracle values. This
   is the pre-generation declaration; adding pairs later (for example a
   targeted logger that reaches `sweeper`/`sweeper_noisy`) requires a new
   preregistration and is out of scope for this version.
3. **Estimand.** The pair's true value difference, measured at H=100 by the
   frozen oracle. No new oracle run is needed: the oracle already stores
   per-episode returns and paired max-statistic intervals for all 36 ordered
   pairs.
4. **Predeclared estimator.** SNDR, the only estimator with a positive rank
   correlation in the uniform study (0.683). DM, PDIS and DR are reported as
   diagnostics and cannot carry the gate.

Proposed acceptance statistic, since ratified by the owner on 28 November (the
ratified text is in section 5i): for every declared pair, the SNDR estimate of
the value difference must (a) have the oracle's sign and (b) lie within the
oracle's simultaneous 95% interval for that pair's true difference. The gate
passes only if both pairs clear both conditions. The difference is the right
target because estimator error partially cancels within a pair, and the oracle
interval is already the joint one used elsewhere in the study.

What this decision costs, stated plainly:

- **Two pairs is a thin gate.** Four directed cells, two independent
  comparisons. A failure is informative; a pass says the stack orders two
  structurally nested pairs, not that it ranks the bank.
- **The pairs are nested fallbacks, so they are the easy cases.** `goal_seek`
  *is* `wall_follow_left` when no goal is visible. A pass here is a lower bound
  on difficulty, and the report must say so rather than presenting it as a
  general OPE result.
- **The claim must be stated as a partial order.** No table in the report may
  rank all nine members from these logs.

Status: the decision is recorded. Section 5f reports the measured data-path
outcome and section 5g the gate outcome.

## 5f. Pairwise data path measured: acceptance met, margin thin (21 November 2026)

The declared logs were generated and checked before any estimator was run.
`scripts/w2_pairwise_logs.py` rolls out 5,000 episodes per log at the declared
seed 21000000, computes every directed cell's exact full-episode weight, and
checks the two pre-gate conditions. Dataset sha256
`ab6b2d7ef65fc4fc…`; generation is deterministic, so the hash pins the data
without committing a large artifact.

Measured (`reports/fourrooms-pairwise-logs.md`, `.json`; six tests):

- **ESS passes in all four directed cells**, with ESS / n from 0.103 to 0.639.
  The weakest cell is `wall_follow_right` -> `perturbed_goal_seek` at 0.103,
  about 514 effective episodes of 5,000.
- **Plumbing passes exactly.** With target equal to logger every weight is 1,
  and the weighted mean reproduces the empirical mean with maximum absolute
  error 0.
- **The two directions are not equally informative.** `wall_follow_left`
  reaches the goal rarely (mean return 0.022 against `goal_seek`'s 0.308), so
  its logs carry little reward signal; the pair difference is mostly carried by
  the goal-seeking member's logs.

The margin is thin, and it is a property of the realised sample rather than of
the design. ESS divides by the sum of squared weights, so one episode with a
large weight can hold most of the sum of squares: the largest weight in this
run is 134, and the 500-episode pilot's 0.664 for `goal_seek` ->
`wall_follow_left` becomes 0.106 at 5,000 episodes for the same direction.
`scripts/w2_pairwise_stability.py` repeats the generation at 500 episodes per
log for six seeds (a fixed offset grid, not a random sample) and measures the
same mechanism: across 24 directed cells the median ESS / n is 0.627 and
typical cells keep 0.60-0.67 of their episodes, while one cell at one seed
falls to 0.022 because a single episode draws weight 151. Exactly one of the
24 cells is below the threshold.

Consequence for the gate:

- The declared dataset is usable: 514 effective episodes is enough to estimate
  a pair difference, and the dataset is the one the protocol names.
- The acceptance check is not a stable property of the design, so it must be
  reported as a realised-sample check with its measured margin, never as a
  guarantee that a re-run would pass.
- The seed was declared before generation. No seed search is permitted, and a
  future re-run that fails the check is reported as a failure rather than
  reseeded.
- If a robust acceptance is wanted later, the options are more episodes (the
  tail may keep the fraction low or lower it) or weight truncation (which
  changes the estimator and needs its own preregistration). Neither is done
  here.

Status: the data path passes its pre-gate checks at the declared configuration,
with a thin margin; the estimator comparison — the actual W2 gate — has not
been run.

## 5g. The W2 gate, run: ordering recovered, magnitudes not (21 November 2026)

The estimator comparison was run on the declared dataset. `scripts/run_w2_pairwise_gate.py`
re-generates the four logs (5,000 episodes each, seed 21000000), verifies that
their canonical hash equals the committed `ab6b2d7e…` and refuses to estimate
otherwise, pools the two logs of each pair into one dataset with per-step
`pscore`, cross-fits the Ridge Q-hat in two trajectory-level folds, and runs DM,
PDIS, DR and SNDR.

Result under the proposed rule of section 5e — sign agreement plus containment
in the oracle's simultaneous 95% interval, both pairs:

| pair | SNDR difference | oracle difference | oracle 95% | sign | inside |
|---|---:|---:|---|---|---|
| `goal_seek`/`wall_follow_left` | 0.2453 | 0.2706 | [0.2533, 0.2879] | yes | no |
| `perturbed_goal_seek`/`wall_follow_right` | 0.0466 | 0.0611 | [0.0507, 0.0714] | yes | no |

**The gate fails.** The predeclared estimator SNDR misses by 0.025 and 0.015
(4.4 and 4.2 oracle standard errors). All eight cells across the four
estimators have the oracle's sign and all eight lie below the interval, so the
miss is one-signed, not noise. DM, PDIS and DR fail by more: DR by 0.049 and
0.020, PDIS by 0.128 and 0.029, DM by 0.246 and 0.055. The predeclared choice
was already the best of the four, so this is not an estimator swap away from
passing.

Why, measured (`reports/fourrooms-gate-diagnosis.md`, `.json`; derived from the
committed artifacts, no rollouts re-run):

- **The pooled estimate is diluted by the fallback log.** Both logs supply
  comparable normalising mass, so a log that says little about the target still
  carries about half the estimate. Pooled PDIS — the estimator without a Q-hat
  baseline — sits within 0.005 of the equal-weight average of the two
  per-logger SNIS cells in all four cases.
- **The fallback log says almost nothing about the goal-seeking policy.** Its
  estimate is 0.025 against a true 0.293, so pooling it in drags the estimate
  down by about half of that gap. The Q-hat baseline recovers part of it
  (SNDR is the closest of the four), not all.
- **A post hoc counterfactual passes.** Estimating both policies from the
  goal-seeking log alone gives 0.2844 and 0.0688, inside both intervals. It is
  reported to isolate the mechanism and it is **not** a gate result: it drops
  half the data and was chosen after seeing the failure.

Is it just a small-sample effect? Tested on the same dataset
(`reports/fourrooms-dilution-scaling.md`, hash-verified, no new data): the
pooled difference is **flat** from 500 to 5,000 episodes per log — 0.176, 0.176,
0.179, 0.175 against an oracle 0.271 for the first pair, and 0.034, 0.035,
0.041, 0.039 against 0.061 for the second. Within the observed range, more
episodes do not move the estimate, so this is structural at the declared design
rather than a wobble that a modestly larger run would fix. Beyond 5,000 episodes
per log is untested.

Nor is it a variance problem. A stratified bootstrap (1,000 resamples, episodes
resampled within each log) puts the pooled IS difference's standard error at
0.0037 and 0.0038, and the oracle lies 26 and 6 standard errors outside
(`reports/fourrooms-gate-uncertainty.md`, `.json`). The estimate is precise and
biased, so an acceptance rule widened for estimator uncertainty would still
fail. That removes the second of the two proposed fixes and leaves the
structural one.

What the gate now says, and does not:

- The stack **orders** both declared pairs correctly: 8 of 8 signs match.
- The stack **does not recover the size** of either gap at this sample size.
  The binding constraint is the declared pooling, not the estimators'
  ordering ability.
- Nothing about a nine-member ranking, nothing about the other seven members,
  nothing about the OPE interval's own coverage, nothing about other horizons
  or loggers.

Status: at the time of this run the gate was a **failure under the proposed
rule**, and the acceptance statistic had not yet been ratified by the owner.
The run is reported as "under the proposed rule", not as a settled verdict on
the OPE stack. The logging change measured in section 5h was then approved and
run; the owner ratified the acceptance rule on 28 November, and the mixture gate
under it also failed (section 5j), so this is no longer an unratified result.

## 5h. Mixture-logging pilot: a per-pair behaviour mixture clears the data-path check (25 November 2026, recorded 28 November)

Section 5g left one structural option: a logger with genuine support over both
targets' trajectories. The owner approved piloting it on 25 November. This is a
**data-path pilot only**: it computes weights, ESS and coverage, and no return,
SNIS, pair difference or oracle value. A test in
`tests/test_mixture_logging_pilot.py` fails if a value estimate appears in the
artifact, so it cannot be quoted as a gate result.

**Design.** For each declared pair, log with

    mu(a|s) = alpha * pi_A(a|s) + (1 - alpha) * pi_B(a|s),

declared before generation. Both members are components, so the *step-level*
ratio satisfies `pi_i/mu <= max(1/alpha, 1/(1-alpha))`. That bound does not
carry to the episode, which is a product over up to 100 steps, so ESS is
measured rather than implied. Because the mixture weight is itself a design
choice, alpha was treated as a declared parameter and swept on a fixed grid
`{0.3, 0.5, 0.6, 0.7, 0.8}` at 5,000 episodes per log, with the selection rule
fixed before any cell was computed:

> choose the smallest alpha whose four (pair, target) cells all have
> ESS / n >= 0.10 at the declared seed 21000000; if none does, the design fails
> this check and no confirmation run is made.

The selected alpha is then confirmed on two further declared seeds,
21001000 and 21002000. Seeds were not searched.

**Result** (`reports/fourrooms-mixture-logging-pilot.md`, `.json`):

| alpha | worst grid ESS / n | clears |
|---:|---:|---|
| 0.3 | 0.004 | no |
| 0.5 | 0.046 | no |
| 0.6 | 0.039 | no |
| 0.7 | 0.220 | yes |
| 0.8 | 0.003 | no |

At alpha 0.7 the four grid cells are 0.309, 0.557, 0.220 and 0.447; the two
confirmation seeds give 0.316-0.573 across their eight cells, all above the
threshold. Every log contains successful episodes (success rate 0.266-0.348
across all cells), which is the coverage the fallback-only log lacked: half of
each pair's episodes are driven by each member by construction. The per-step
ratio stays inside its per-alpha ceiling in every cell; the tightest cell sits
at 99.3% of its bound, so the bound is nearly saturated and is a correctness
check on the arithmetic rather than a margin.

**Two limits on that pass.**

1. It is not monotone in alpha. 0.3, 0.5, 0.6 and 0.8 each fail at least one
   cell, and the failing cell moves between members (at 0.5 the goal-seeking
   cell collapses to 0.046; at 0.8 the perturbed-goal cell collapses to 0.003).
   So alpha 0.7 is a workable region at these three seeds, not evidence of a
   smooth margin, and a future protocol should declare it rather than treat it
   as robust.
2. ESS health is necessary but demonstrably not sufficient. The declared
   single-policy logs passed this same 0.10 check in all four cells
   (0.103-0.639) and the gate still failed, because a healthy weight
   distribution says nothing about whether the returns attached to the
   high-weight episodes belong to the target. What the mixture changes is the
   trajectory mass, not the ESS statistic; only a value estimate can test
   whether that helped.

One measurement correction is also recorded: at 100 episodes alpha 0.5 showed
ESS / n 0.54-0.61 and looked healthy, while at 5,000 episodes the goal cell is
0.046. ESS falls as the weight tail appears with n, so alpha must never be
chosen on a small run. The grid above is at the protocol's own size for this
reason.

**What this licenses.** A preregistered gate run at alpha 0.7 on these pairs,
with the acceptance statistic ratified first. The owner ratified the section 5e
rule on 28 November 2026, and the protocol for that run is preregistered in
section 5i below, committed before generation. It does not license a gate run
before that, and it does not show the gate would pass: the pilot measured the
data path, and the check it passes is one the failed design also passed.

**What it does not establish.** Nothing about gate accuracy; nothing about the
other seven bank members; nothing about alphas outside the grid (not extended
after seeing these cells); and the success rate is a trajectory fact, not a
value.

## 5i. Preregistered mixture gate: protocol, committed before generation (28 November 2026)

The owner ratified the acceptance rule on 28 November 2026: for every declared
pair the predeclared estimator SNDR must have the oracle's sign and lie inside
the oracle's simultaneous 95% interval, and both pairs must pass. This section
fixes the rest of the protocol before the run. It is committed ahead of the
result, and the script (`scripts/run_w2_mixture_gate.py`) and its tests are in
the same commit.

**Design.** One log per declared pair, generated by

    mu(a|s) = 0.7 * pi_A(a|s) + 0.3 * pi_B(a|s),

the alpha selected by the section 5h grid rule, which was fixed before any cell
was computed. 5,000 episodes per log, base seed 21000000, reset seed
`base_seed + i`, action RNG `default_rng(base_seed + 7919)`: the same seed rule
as the declared single-policy logs, so the only change from section 5f is the
logger.

Both targets are off-policy from the same data, with step-level ratios bounded
by `max(1/alpha, 1/(1-alpha)) = 3.33` for the goal-seeking member and 1.43 for
the wall-following member. This replaces the section 5g pooling of two
single-policy logs with one mixture log per pair.

**Data path, checked before any estimate.** For both targets of both pairs,
ESS / n must be at least 0.10, and the value must reproduce the pilot's
recorded cell at the same alpha and seed to 1e-9. The second condition is the
important one: it proves the gate is estimating from the trajectories the pilot
measured. If either condition fails, the script stops and no estimate is made.

**Estimator.** SNDR, as in section 5g. DM, PDIS and DR are reported as
diagnostics and cannot carry the gate. Q-hat is the same Ridge reward-to-go
regression, 2-fold cross-fitted by trajectory with seed 21000017.

**Acceptance.** Both declared pairs must have the oracle's sign and the SNDR
difference must lie inside the oracle's simultaneous 95% interval. No seed
search, no alpha change, no re-run on this dataset. A failure closes W2 as a
negative result: the support-covering logger would then have fixed the data
path without fixing the estimate.

**What the run cannot establish.** Nothing about a nine-member ranking; nothing
about the estimator's own sampling error, since the rule compares a point
estimate to an oracle interval; nothing about other alphas, seeds, horizons or
loggers.

## 5j. The mixture gate, run: the data path was fixed, the estimate was not - 28 November 2026

The preregistered run happened once, on the committed design fixed in section
5i above (this section describes a run whose protocol was fixed before
generation). Result: **FAIL** under the ratified rule.

### Outcome

| pair | SNDR estimate | oracle | oracle 95% | sign | inside | passes |
|---|---:|---:|---|---|---|---|
| `goal_seek`/`wall_follow_left` | 0.1752 | 0.2706 | [0.2533, 0.2879] | yes | no | no |
| `perturbed_goal_seek`/`wall_follow_right` | 0.1579 | 0.0611 | [0.0507, 0.0714] | yes | no | no |

The gate **failed**, under the predeclared estimator SNDR, with both pairs
having the correct sign and both falling outside the oracle's simultaneous
95% interval. DM, PDIS and DR fail as diagnostics as well (all eight cells
have the right sign and all lie outside the interval); DM misses most (first
pair 0.0207, second 0.0171).

### The data path was satisfied, exactly

The run checked the data path before any estimate and accepted it: ESS / n
was at or above 0.10 for all four cells, and every cell's ESS reproduced the
pilot's recorded value to 1e-9 at the same alpha and seed. The estimate was
therefore made on the same trajectories the pilot measured, under the mixture
at alpha 0.7.

### Reading

The support-covering logger did not rescue the gate. It supplied the
goal-reaching trajectory mass that the fallback-only log lacked, but the
result misses by a different amount: first pair 0.1752, second pair 0.1579,
both outside the interval. All four estimators fail; the second pair's PDIS
happened to be inside, but PDIS is a diagnostic and cannot carry the gate.

The conclusion is narrower than before: the support-covering logger is not the
whole problem. The data path is now sound (ESS satisfied, exact reproduction
of the pilot cells, step-level ratios bounded by `max(1/alpha,
1/(1-alpha))`), and the estimate still misses. What remains missing is the
value model: SNDR's Q-hat baseline or the estimator itself does not recover
the oracle difference under the mixture, and no change of the logging support
or of the estimator fixes it within this design.

### Status

The gate is a **failure under the ratified rule**, and the run is final: the
protocol was fixed before generation and the acceptance statistic was ratified
before the run. It is reported as a failure, not as provisional, and it closes
the W2 gate sequence. Licensing and release scope were settled separately on the
same day (section 6); this section only closes the gate.

## 5k. Preregistered value-model experiment: the Q-hat had no clock - 30 November 2026

The gate failed under the ratified rule and that verdict stands (section 5j).
The gate's own reading points at one remaining component: the value model. This
section preregisters a **new experiment** that changes exactly that component.
It is not a re-run of the gate, and no outcome here revises section 5j.

**Motivation, from measurements already in this document.** Section 1 records
that the 7x7x3 view alone is not Markov, that only 315 transitions per million
carry a reward, and that each reward is `1 - 0.9 * t / 100` at the goal. The
value of a state therefore depends strongly on the step index: the same view at
step 5 and at step 95 are worth different amounts because the goal reward decays
with arrival time. The gate's Q-hat regresses reward-to-go on
`(view, direction, action one-hot)` and contains no step index, so it cannot
represent that time profile. This is a hypothesis about the measured bias, not a
conclusion.

**Design, fixed before generation.**

- logs: identical to the gate. Same generator, per-pair behaviour mixture at
  `alpha = 0.7`, 5,000 episodes, base seed 21000000. The data-path check must
  reproduce the pilot cells to 1e-9, or the script stops before estimating.
- folds and seeds: unchanged. 2-fold cross-fitting by trajectory, Q-hat seed
  `BASE_SEED + 17`.
- the only changed factor: the Q-hat feature map adds `t / (T-1)` and
  `1 - t / (T-1)`.
- estimators: unchanged. DM, PDIS and DR are diagnostics; SNDR is the estimator
  the ratified rule names.
- reading: the ratified containment rule is applied descriptively to each pair,
  and both outcomes are reported.
- one run. No seed search, no alpha change, no horizon change, no new data.

**Predeclared expectations.** The first pair's SNDR difference (0.1752 against
an oracle of 0.2706) should move upward if the missing clock is part of the
mechanism; whether it reaches the interval is the open question. The second
pair's true difference is small (0.0611) and its estimate was low by a similar
margin, so it is the harder case. If neither pair moves toward its oracle, the
step index is not the explanation and the negative result stands for a different
reason.

**Predeclared reading.**

- both pairs inside their intervals: the value model, not the logging design,
  was the binding constraint. Reported as a positive result of a new
  experiment. Section 5j remains the gate verdict.
- first pair inside, second outside: partial mechanism, recorded as such.
- neither inside: the clock is not the explanation; the negative result is
  strengthened, not reversed.

The experiment is `scripts/run_w2_value_model_experiment.py`, writing
`reports/fourrooms-value-model-time-features.md` and `.json`.

### Result: the clock is not the explanation - 30 November 2026

The run happened once, after this section was committed and after the log
regeneration reproduced the pilot digest
(`e21b352f…d8d2b16c`), so the estimate is on the same 10,000 trajectories the
gate used. Data path: ESS/n 0.309/0.557/0.220/0.447, all above 0.10 and equal
to the pilot cells.

| pair | SNDR with clock | SNDR at gate | oracle [95%] | inside |
|---|---:|---:|---|---|
| `goal_seek`/`wall_follow_left` | 0.1810 | 0.1752 | 0.2706 [0.2533, 0.2879] | no |
| `perturbed_goal_seek`/`wall_follow_right` | 0.1488 | 0.1579 | 0.0611 [0.0507, 0.0714] | no |

Both signs are still correct, and both estimates are still outside their
intervals. The first pair moved +0.0058, which is 8% of its 0.0723 gap to the
interval; the second moved -0.0091 toward its oracle, which is 12% of its
0.0774 gap. The clock alone changes the estimate by a tenth of what is missing.
Under the predeclared reading this is the **neither inside** branch: the missing
step index is not the explanation, so the negative result is strengthened, not
reversed. The second pair's PDIS difference (0.0512) happens to fall inside its
interval, but PDIS is a diagnostic under the ratified rule and cannot carry the
reading.

What this does license is a narrower statement: the failure is not caused by a
Q-hat that omits the reward's time profile. It is consistent with the value
model being unable to represent the 315-reward-per-million signal at all under
this state featurisation, and with the estimator variance; this experiment does
not separate those two. The nine-policy bank is still not ranked here: two
pairs, one estimator family, one seed.

## 6. What is blocked

Nothing in the W2 gate sequence is blocked. On 28 November the owner settled
licensing (MIT for the code; the umaze dataset keeps its CC-BY-4.0 card),
release scope (engineering contribution with a documented negative result) and
the platform promise (Linux CI-tested, Windows maintainer-tested, macOS
best-effort).

Two standing limits remain, and neither is a pending decision:

- Logger semantics for the existing uniform dataset: the `pscore = 1/7`
  assumption is inherited from the documented random behaviour and is not
  independently verified from the data. The pairwise and mixture logs are
  generated in-repo with exact probabilities and do not depend on it.
- The original raw artifacts are unrecoverable, so historical timing results
  cannot be reconstructed from the SQLite snapshot.

## 7. What was done, and what is next

Done: pinned and identified the generating environment; validated it by exact
replay; implemented the bank with exact `pi(a|s)` and its tests; built the
oracle with paired max-statistic intervals and disjoint seeds; built the
OPE-versus-oracle comparison on the existing seeded split; measured how the
overlap cliff depends on horizon (section 5a); measured how much of the OPE
result is the split rather than the bank (section 5b); measured whether
behaviour-aware logging rescues the full bank and found that the single-mixture
form does not (section 5d); chose the pairwise/partial-order form and declared
its pair set (section 5e); generated the pairwise logs and passed the ESS and
plumbing checks at the declared seed, with a thin, tail-driven margin measured
across seeds (section 5f); ran the pairwise gate and found that it orders both
pairs correctly but underestimates both differences, so it fails the proposed
containment rule (section 5g); measured that more episodes do not shrink the
shortfall within 500-5,000 per log and that the residual is bias rather than
variance (section 5g, `reports/fourrooms-dilution-scaling.md`,
`reports/fourrooms-gate-uncertainty.md`); measured that reweighting the
declared logs cannot rescue it either, since the first pair tolerates at most
11% of its estimate on the fallback log while ESS assigns 39%
(`reports/fourrooms-weighting-bounds.md`); and piloted the support-covering
logger the owner approved, a per-pair behaviour mixture, which clears the ESS
check at alpha 0.7 on the grid seed and on two confirmation seeds, with the
caveats that the pass is non-monotone in alpha and that the failed design
passed the same ESS check (section 5h,
`reports/fourrooms-mixture-logging-pilot.md`); and ran the preregistered
mixture gate once under the ratified rule, which failed with both pairs
outside the oracle interval (section 5j,
`reports/fourrooms-mixture-gate.md`).

Next: nothing in the W2 gate sequence. It closed as a negative result on
28 November under the ratified rule (section 5j). The licensing, release-scope
and platform decisions that once gated publication were settled the same day
(section 6). The one further attempt that the protocol allowed, a preregistered
value-model experiment adding the step index to the Q-hat, was registered in
section 5k before generation and run once; it moved both estimates by about a
tenth of their gaps and left both outside their intervals (section 5k, result).
That closes the value-model explanation for this design. Any further attempt
would be a new preregistered study with a different state representation or
estimator, not a re-run of this protocol; the declared seed and the
no-seed-search rule stand.

