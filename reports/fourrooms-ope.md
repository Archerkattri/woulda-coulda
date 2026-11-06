# Fourrooms policy-rank OPE gates (real data, known pscores)

- dataset: D4RL/minigrid/fourrooms-random-v0 (behavior uniform over 7 actions, pscore=1/7 verified from data)
- splits: seeded whole-episode permutation, sha256 e874967ffa92b263...; {'dev': 3391, 'select': 3391, 'final': 3392} episodes
- nuisance: cross-fitted Q-hat (dev<->select; final trains on dev+select only)
- policies: ['uniform', 'always_left', 'always_forward', 'always_done']
- DR values per split: dev=0.01781,0.00392,0.02112,0.00677; select=0.02063,0.00747,0.01075,0.00687; final=0.01665,-1.37763,0.01178,0.00615
- spearman dev/select=0.600 select/final=0.800 dev/final=0.800
- undefined pairs: none; tie fractions dev=0.000, select=0.000, final=0.000
- gate bands: kill<0.2, weak<0.7, pass>=0.7 -> WEAK: no replay-predicts-fresh policy claim supported
- DR variance flag: max|DR|=1.378 at (final, always_left) — EXPLOSION (|DR|>1 on [0,~1]-bounded returns; classic long-horizon IS variance, SNDR/DM stay contained)

## Full estimator x policy values

| split | policy | dm | pdis | dr | sndr |
|---|---|---|---|---|---|
| dev | uniform | 0.00683 | 0.01787 | 0.01781 | 0.01781 |
| dev | always_left | 0.00689 | 0.00000 | 0.00392 | 0.00388 |
| dev | always_forward | 0.00818 | 0.01624 | 0.02112 | 0.02068 |
| dev | always_done | 0.00677 | 0.00000 | 0.00677 | 0.00677 |
| select | uniform | 0.00721 | 0.02065 | 0.02063 | 0.02063 |
| select | always_left | 0.00728 | 0.00000 | 0.00747 | 0.00721 |
| select | always_forward | 0.00827 | 0.00205 | 0.01075 | 0.00916 |
| select | always_done | 0.00687 | 0.00000 | 0.00687 | 0.00687 |
| final | uniform | 0.00634 | 0.01676 | 0.01665 | 0.01665 |
| final | always_left | 0.00641 | 0.00000 | -1.37763 | 0.00395 |
| final | always_forward | 0.00754 | 0.00205 | 0.01178 | 0.01237 |
| final | always_done | 0.00615 | 0.00000 | 0.00615 | 0.00615 |

Notes: rewards are sparse (3.1% nonzero episodes); Q-hat is a cross-fitted Ridge reward-to-go model (each split is scored by a model trained on its allowed nuisance episodes only); variable lengths padded to T=100 with IS weight exactly 1 (see module docstring for the exactness argument). If rho ~ 0, no replay-predicts-fresh policy claim may be made (V4 kill honored).
