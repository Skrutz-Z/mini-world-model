import random

import pytest

from world_model import WorldModel, default_grid
from world_model.env import GridWorld
from world_model.experiment import collect


def test_walls_block_movement_and_goal_is_terminal():
    env = GridWorld(width=3, height=1, goal=(2, 0), walls=frozenset({(1, 0)}))
    rng = random.Random(0)
    assert env.step((0, 0), 3, rng) == ((0, 0), -0.01, False)  # wall ahead: stay put
    env2 = GridWorld(width=3, height=1, goal=(1, 0))
    assert env2.step((0, 0), 3, rng) == ((1, 0), 1.0, True)


def test_hazard_ends_the_episode_with_penalty():
    env = GridWorld(width=3, height=1, goal=(2, 0), hazards=frozenset({(1, 0)}))
    assert env.step((0, 0), 3, random.Random(0)) == ((1, 0), -1.0, True)


def test_stepping_from_terminal_is_an_error():
    env = GridWorld(width=2, height=1, goal=(1, 0))
    with pytest.raises(ValueError):
        env.step((1, 0), 0, random.Random(0))


def test_invalid_goal_and_slip_are_rejected():
    with pytest.raises(ValueError):
        GridWorld(width=2, height=1, goal=(0, 0), walls=frozenset({(0, 0)}))
    with pytest.raises(ValueError):
        GridWorld(width=2, height=1, goal=(1, 0), slip=1.0)


def test_render_shows_goal_walls_and_hazards():
    text = default_grid().render()
    assert "G" in text and "#" in text and "X" in text


def test_model_learns_deterministic_transitions_exactly():
    env = GridWorld(width=3, height=1, goal=(2, 0))
    model = WorldModel().train(collect(env, 500, seed=1))
    assert model.most_likely_next((0, 0), 3) == (1, 0)
    assert model.next_distribution((0, 0), 3) == {(1, 0): 1.0}
    assert model.accuracy(collect(env, 200, seed=2)) == 1.0


def test_unseen_pairs_are_flagged_unknown():
    model = WorldModel()
    assert not model.known((0, 0), 0)
    assert model.next_distribution((0, 0), 0) == {}
    assert model.confidence((0, 0), 0) == 0


def test_confidence_rises_with_visits():
    model = WorldModel()
    model.update((0, 0), 0, (0, 0), -0.01)
    first = model.confidence((0, 0), 0)
    for _ in range(10):
        model.update((0, 0), 0, (0, 0), -0.01)
    assert model.confidence((0, 0), 0) > first
