# FourRooms dataset facts for the W2 policy bank (measured)

- dataset: `D4RL/minigrid/fourrooms-random-v0`, sha256 `579acffbdc615f05...`
- episodes: 10174; steps: 1000070; split sha256 `e874967ffa92b263...`
- split sizes: {'dev': 3391, 'select': 3391, 'final': 3392}
- observation: image (7, 7, 3) uint8 plus direction (0-3)

## Episodes and actions

- episode length: min 1, median 100, max 100; full-length share 0.9695
- action counts: {0: 143454, 1: 142333, 2: 142965, 3: 142997, 4: 142679, 5: 142578, 6: 143064}
- direction counts: {0: 251128, 1: 249068, 2: 249715, 3: 250159}
- distinct start observations: 1857; final starts seen in dev+select: 3392/3392

## Reward structure

- nonzero reward events: 315 / 1000070 steps (0.000315)
- episodes with 0/1/>1 nonzero rewards: 9859/315/0
- MiniGrid law check `r = 1 - 0.9*t/100`: 315/315 events agree
- observed reward values (3 dp): {0.1: 5, 0.109: 1, 0.118: 3, 0.127: 1, 0.136: 1, 0.145: 2, 0.154: 1, 0.181: 3, 0.19: 4, 0.199: 1, 0.208: 3, 0.217: 5, 0.226: 1, 0.235: 2, 0.244: 4, 0.253: 4, 0.262: 5, 0.271: 2, 0.28: 4, 0.289: 3, 0.298: 1, 0.307: 5, 0.316: 1, 0.325: 4, 0.334: 1, 0.343: 3, 0.352: 1, 0.361: 4, 0.37: 4, 0.379: 4, 0.388: 7, 0.397: 3, 0.406: 2, 0.415: 1, 0.424: 5, 0.433: 4, 0.442: 1, 0.451: 4, 0.46: 2, 0.469: 5, 0.478: 2, 0.487: 3, 0.496: 3, 0.514: 3, 0.523: 2, 0.532: 1, 0.541: 3, 0.55: 3, 0.559: 3, 0.568: 3, 0.577: 3, 0.586: 2, 0.595: 2, 0.604: 2, 0.613: 4, 0.622: 1, 0.631: 1, 0.64: 1, 0.649: 3, 0.658: 6, 0.667: 1, 0.676: 4, 0.685: 5, 0.694: 3, 0.703: 8, 0.712: 5, 0.721: 5, 0.73: 2, 0.739: 4, 0.748: 3, 0.757: 3, 0.766: 5, 0.775: 4, 0.784: 3, 0.793: 2, 0.802: 3, 0.811: 1, 0.82: 2, 0.829: 3, 0.838: 6, 0.847: 4, 0.856: 3, 0.865: 3, 0.874: 4, 0.883: 5, 0.892: 5, 0.901: 5, 0.91: 5, 0.919: 7, 0.928: 7, 0.937: 4, 0.946: 5, 0.955: 4, 0.964: 2, 0.973: 4, 0.982: 5, 0.991: 3}
- consequence: reward is a function of the step at which the goal is reached, not of the local observation alone. Any state for value modelling must carry the step index (or the step budget).

## Observation aliasing and coverage

- distinct (observation, direction, action) keys in dev+select: 70427
- keys with more than one observed next observation: 6298 (0.0894)
- final-split keys already seen in dev+select: 300256/334028 (0.8989)

Consequences for W2:

1. A tabular model on the 7x7 view is not Markov; about one in eleven seen keys has an ambiguous successor, because the view does not reveal cells outside it.
2. Reward cannot be predicted from the view; it needs the step count.
3. About one in ten final-split keys is unseen, so a model-based oracle would have to extrapolate exactly where the logged coverage ends.
4. The four fixed policies in `minari_ope` are stateless, which is why their values sit within a few thousandths of each other.

Scope: these are properties of one random-policy dataset, not a claim about other FourRooms variants or about policy values.
