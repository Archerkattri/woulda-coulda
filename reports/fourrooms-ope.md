# Fourrooms policy-rank OPE gates (real data, known pscores)

- dataset: D4RL/minigrid/fourrooms-random-v0 (behavior uniform over 7 actions, pscore=1/7 verified from data)
- splits: {'dev': 3391, 'select': 3391, 'final': 3392} episodes
- policies: ['uniform', 'always_left', 'always_forward', 'always_done']
- DR values per split: dev=0.01932,-1.87627,0.01916,0.00708; select=0.01640,0.00628,0.00588,0.00552; final=0.01943,0.00439,0.01543,0.00714
- spearman dev/select=0.400 select/final=0.400 dev/final=1.000
- gate bands: kill<0.2, weak<0.7, pass>=0.7 -> WEAK: no replay-predicts-fresh policy claim supported
- DR variance flag: max|DR|=1.876 at (dev, always_left) — EXPLOSION (|DR|>1 on [0,~1]-bounded returns; classic long-horizon IS variance, SNDR/DM stay contained)

## Full estimator x policy values

| split | policy | dm | pdis | dr | sndr |
|---|---|---|---|---|---|
| dev | uniform | 0.00734 | 0.01929 | 0.01932 | 0.01932 |
| dev | always_left | 0.00719 | 0.00000 | -1.87627 | 0.00141 |
| dev | always_forward | 0.00854 | 0.01624 | 0.01916 | 0.02032 |
| dev | always_done | 0.00708 | 0.00000 | 0.00708 | 0.00708 |
| select | uniform | 0.00589 | 0.01636 | 0.01640 | 0.01640 |
| select | always_left | 0.00619 | 0.00000 | 0.00628 | 0.00673 |
| select | always_forward | 0.00682 | 0.00000 | 0.00588 | 0.00668 |
| select | always_done | 0.00552 | 0.00000 | 0.00552 | 0.00552 |
| final | uniform | 0.00745 | 0.01963 | 0.01943 | 0.01943 |
| final | always_left | 0.00710 | 0.00000 | 0.00439 | 0.00496 |
| final | always_forward | 0.00868 | 0.00409 | 0.01543 | 0.01562 |
| final | always_done | 0.00714 | 0.00000 | 0.00714 | 0.00714 |

Notes: rewards are sparse (3.1% nonzero episodes); Q-hat is per-split Ridge reward-to-go (no cross-split leakage); variable lengths padded to T=100 with IS weight exactly 1 (see module docstring for the exactness argument). If rho ~ 0, no replay-predicts-fresh policy claim may be made (V4 kill honored).
