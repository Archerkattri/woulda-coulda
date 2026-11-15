"""State-dependent policy bank for the FourRooms W2 study.

Every policy is a function of the egocentric 7x7 view alone, so `pi(a|s)` is
exact and can be evaluated both on logged observations and in the simulator.
The view layout was verified against the environment (see
`scripts/validate_fourrooms_simulator.py`): the agent sits at `[3, 6]`,
forward is `[3, 5]`, left is `[2, 6]` and right is `[4, 6]`. The array is
indexed `[x, y]`, which is the encoding used by both the logged dataset and
the pinned simulator.

The bank is deliberately small and preregistered: five deterministic base
policies plus three epsilon-mixtures. Deterministic policies alone are not
usable for importance-weighted OPE (their weights are zero wherever the
logged action differs), so every bank member used for OPE has a uniform
floor. `uniform` is the logged behaviour policy and is kept as a reference.
"""

from __future__ import annotations

from collections import deque

import numpy as np

N_ACTIONS = 7

UNSEEN = 0
EMPTY = 1
WALL = 2
GOAL = 8
LAVA = 9

AGENT_CELL = (3, 6)
FORWARD = (3, 5)
LEFT = (2, 6)
RIGHT = (4, 6)

# action ids in MiniGrid
A_LEFT, A_RIGHT, A_FORWARD = 0, 1, 2

MOVES = {
    A_FORWARD: (0, -1),
    A_LEFT: (-1, 0),
    A_RIGHT: (1, 0),
}


def objects(image: np.ndarray) -> np.ndarray:
    """Object-index channel of a 7x7x3 view."""
    return np.asarray(image)[..., 0]


def blocked(obj: np.ndarray, cell: tuple[int, int]) -> bool:
    """True if the agent should treat `cell` as impassable.

    Unseen cells count as blocked: the policy only acts on what it can see.
    """
    x, y = cell
    if not (0 <= x < obj.shape[0] and 0 <= y < obj.shape[1]):
        return True
    return int(obj[x, y]) in (WALL, UNSEEN, LAVA)


def bfs_first_action(image: np.ndarray) -> int | None:
    """First action on a shortest visible path to a visible goal.

    Returns None when no goal is visible or none is reachable inside the view.
    The search only uses cells the agent can see (walls, unseen and lava are
    impassable), so it never plans through occluded space.
    """
    obj = objects(image)
    goals = {tuple(int(v) for v in g) for g in np.argwhere(obj == GOAL)}
    if not goals:
        return None
    start = AGENT_CELL
    seen = {start}
    # queue entries: (cell, first_action)
    queue: deque[tuple[tuple[int, int], int | None]] = deque([(start, None)])
    while queue:
        (x, y), first = queue.popleft()
        if (x, y) in goals and first is not None:
            return first
        for action, (dx, dy) in MOVES.items():
            nxt = (x + dx, y + dy)
            if nxt in seen or blocked(obj, nxt):
                continue
            seen.add(nxt)
            queue.append((nxt, action if first is None else first))
    return None


def _turn_toward_left() -> int:
    return A_LEFT


def _turn_toward_right() -> int:
    return A_RIGHT


def wall_follow(image: np.ndarray, side: str) -> int:
    """Memoryless turn-when-open rule. **Not** a true wall follower.

    `side="left"`: turn left whenever the left cell is open, else go forward
    when possible, else turn right. Because the bank emits one action per
    decision, this cannot do the turn-then-move that hand-on-wall following
    requires, so it spins in open space (measured: 6.5% move rate, 7.2
    distinct cells per episode). Kept as a degenerate control.
    """
    obj = objects(image)
    left_open = not blocked(obj, LEFT)
    fwd_open = not blocked(obj, FORWARD)
    if side == "left":
        if left_open:
            return A_LEFT
        if fwd_open:
            return A_FORWARD
        return A_RIGHT
    right_open = not blocked(obj, RIGHT)
    if right_open:
        return A_RIGHT
    if fwd_open:
        return A_FORWARD
    return A_LEFT


def sweeper(image: np.ndarray) -> int:
    """Forward until blocked, then turn toward the open side."""
    obj = objects(image)
    if not blocked(obj, FORWARD):
        return A_FORWARD
    if not blocked(obj, RIGHT):
        return A_RIGHT
    return A_LEFT


def goal_seek(image: np.ndarray) -> int:
    """Visible-goal BFS with a left-hand fallback."""
    action = bfs_first_action(image)
    if action is not None:
        return action
    return wall_follow(image, "left")


def perturbed_goal_seek(image: np.ndarray) -> int:
    """Goal seek with the turn preference reversed.

    A deliberate suboptimal control: it seeks the goal when the path starts
    straight ahead, but turns the wrong way when a turn is needed.
    """
    action = bfs_first_action(image)
    if action == A_LEFT:
        return A_RIGHT
    if action == A_RIGHT:
        return A_LEFT
    if action is not None:
        return action
    return wall_follow(image, "right")


def _uniform() -> np.ndarray:
    return np.full(N_ACTIONS, 1.0 / N_ACTIONS)


class MixturePolicy:
    """`(1 - epsilon) * base + epsilon * uniform`, with exact probabilities."""

    def __init__(self, name: str, base, epsilon: float):
        if not 0.0 < epsilon <= 1.0:
            raise ValueError("epsilon must be in (0, 1]")
        self.name = name
        self.base = base
        self.epsilon = float(epsilon)

    def base_action(self, image: np.ndarray) -> int:
        return int(self.base(image))

    def action_probs(self, image: np.ndarray) -> np.ndarray:
        probs = np.full(N_ACTIONS, self.epsilon / N_ACTIONS)
        probs[self.base_action(image)] += 1.0 - self.epsilon
        return probs

    def sample(self, image: np.ndarray, rng: np.random.Generator) -> int:
        probs = self.action_probs(image)
        return int(rng.choice(N_ACTIONS, p=probs))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MixturePolicy({self.name!r}, eps={self.epsilon})"


class UniformPolicy:
    """The logged behaviour policy: uniform over the 7 actions."""

    name = "uniform"
    epsilon = 1.0

    def base_action(self, image: np.ndarray) -> int:
        return 0

    def action_probs(self, image: np.ndarray) -> np.ndarray:
        return _uniform()

    def sample(self, image: np.ndarray, rng: np.random.Generator) -> int:
        return int(rng.integers(N_ACTIONS))


def policy_bank(epsilon: float = 0.05) -> dict[str, MixturePolicy | UniformPolicy]:
    """The preregistered bank.

    Membership, mixture weights and epsilon are fixed before any oracle value
    is computed; adding a policy after seeing values is a new study, not an
    extension. `epsilon` is the uniform floor of the deterministic bases.
    """
    return {
        "uniform": UniformPolicy(),
        "goal_seek": MixturePolicy("goal_seek", goal_seek, epsilon),
        "goal_seek_noisy": MixturePolicy("goal_seek_noisy", goal_seek, 0.2),
        "perturbed_goal_seek": MixturePolicy(
            "perturbed_goal_seek", perturbed_goal_seek, epsilon
        ),
        "wall_follow_left": MixturePolicy(
            "wall_follow_left", lambda im: wall_follow(im, "left"), epsilon
        ),
        "wall_follow_right": MixturePolicy(
            "wall_follow_right", lambda im: wall_follow(im, "right"), epsilon
        ),
        "sweeper": MixturePolicy("sweeper", sweeper, epsilon),
        "sweeper_noisy": MixturePolicy("sweeper_noisy", sweeper, 0.2),
        "near_behavior": MixturePolicy("near_behavior", goal_seek, 0.7),
    }


BANK_NAMES = tuple(policy_bank())
