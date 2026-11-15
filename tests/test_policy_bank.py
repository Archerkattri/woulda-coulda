"""Tests for the state-dependent FourRooms policy bank."""

from __future__ import annotations

import numpy as np
import pytest

from woulda_coulda.policy_bank import (
    A_FORWARD,
    A_LEFT,
    A_RIGHT,
    BANK_NAMES,
    EMPTY,
    GOAL,
    N_ACTIONS,
    WALL,
    bfs_first_action,
    policy_bank,
    wall_follow,
)


def make_view(goal=None, walls=(), unseen=()):
    """7x7x3 view with an empty grid, optional goal/walls/unseen cells."""
    view = np.zeros((7, 7, 3), dtype=np.uint8)
    view[..., 0] = EMPTY
    for x, y in walls:
        view[x, y, 0] = WALL
    for x, y in unseen:
        view[x, y, 0] = 0
    if goal is not None:
        view[goal[0], goal[1], 0] = GOAL
    view[3, 6, 0] = EMPTY  # agent cell
    return view


def test_bank_is_preregistered():
    assert BANK_NAMES == (
        "uniform",
        "goal_seek",
        "goal_seek_noisy",
        "perturbed_goal_seek",
        "wall_follow_left",
        "wall_follow_right",
        "sweeper",
        "sweeper_noisy",
        "near_behavior",
    )
    for name, policy in policy_bank().items():
        assert policy.name == name


@pytest.mark.parametrize("name", [n for n in BANK_NAMES if n != "uniform"])
def test_probs_are_distributions_with_uniform_floor(name):
    policy = policy_bank()[name]
    view = make_view(goal=(3, 2))
    probs = policy.action_probs(view)
    assert probs.shape == (N_ACTIONS,)
    assert probs.sum() == pytest.approx(1.0)
    assert (probs >= policy.epsilon / N_ACTIONS - 1e-12).all()
    assert probs[policy.base_action(view)] >= 1.0 - policy.epsilon


def test_bfs_forward_left_and_unreachable():
    assert bfs_first_action(make_view(goal=(3, 2))) == A_FORWARD
    assert bfs_first_action(make_view(goal=(1, 6))) == A_LEFT
    assert bfs_first_action(make_view(goal=(5, 6))) == A_RIGHT
    # Goal visible but fully walled off inside the view.
    blocked = make_view(
        goal=(3, 1),
        walls=((3, 5), (2, 6), (4, 6), (2, 5), (4, 5)),
    )
    assert bfs_first_action(blocked) is None
    # No goal at all.
    assert bfs_first_action(make_view()) is None


def test_bfs_does_not_plan_through_unseen():
    # Left and right are walled; the only open cell ahead is unseen.
    view = make_view(goal=(3, 2), walls=((2, 6), (4, 6)), unseen=((3, 5),))
    assert bfs_first_action(view) is None


def test_wall_follow_rules():
    open_left = make_view()
    assert wall_follow(open_left, "left") == A_LEFT
    assert wall_follow(open_left, "right") == A_RIGHT

    # Left blocked, forward open -> forward.
    left_blocked = make_view(walls=((2, 6),))
    assert wall_follow(left_blocked, "left") == A_FORWARD

    # Left and forward blocked -> turn right.
    both_blocked = make_view(walls=((2, 6), (3, 5)))
    assert wall_follow(both_blocked, "left") == A_RIGHT


def test_sampling_follows_the_declared_probs():
    rng = np.random.default_rng(7)
    policy = policy_bank()["goal_seek"]
    view = make_view(goal=(3, 2))
    probs = policy.action_probs(view)
    draws = np.array([policy.sample(view, rng) for _ in range(20_000)])
    empirical = np.bincount(draws, minlength=N_ACTIONS) / len(draws)
    assert np.abs(empirical - probs).max() < 0.01


def test_goal_seek_prefers_visible_goal():
    policy = policy_bank()["goal_seek"]
    # Goal straight ahead: the mixture puts almost all mass on forward.
    assert policy.base_action(make_view(goal=(3, 3))) == A_FORWARD
    # Goal two cells to the left: left is the shortest first move.
    assert policy.base_action(make_view(goal=(1, 6))) == A_LEFT
    assert policy.base_action(make_view(goal=(5, 6))) == A_RIGHT


def test_perturbed_goal_seek_reverses_turns():
    policy = policy_bank()["perturbed_goal_seek"]
    assert policy.base_action(make_view(goal=(1, 6))) == A_RIGHT
    assert policy.base_action(make_view(goal=(5, 6))) == A_LEFT
    assert policy.base_action(make_view(goal=(3, 3))) == A_FORWARD
