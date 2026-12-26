import random
from collections import deque

from world_model import WorldModel, evaluate, explain_state, plan
from world_model.env import ACTIONS, DELTAS, GridWorld
from world_model.experiment import collect


def bfs_distance(env: GridWorld, start):
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        s, d = queue.popleft()
        if s == env.goal:
            return d
        for dx, dy in DELTAS.values():
            n = (s[0] + dx, s[1] + dy)
            if env.passable(n) and n not in seen:
                seen.add(n)
                queue.append((n, d + 1))
    return None


def test_plan_on_deterministic_grid_reaches_goal_in_shortest_steps():
    env = GridWorld(width=4, height=3, goal=(3, 2), walls=frozenset({(1, 0), (1, 1)}))
    model = WorldModel().train(collect(env, 3000, seed=4))
    p = plan(model, env)
    start = (0, 0)
    s, steps = start, 0
    while not env.is_terminal(s) and steps < 50:
        s, _, _ = env.step(s, p.policy[s], random.Random(0))
        steps += 1
    assert s == env.goal
    assert steps == bfs_distance(env, start)


def test_optimism_drives_exploration_of_unknown_actions():
    env = GridWorld(width=3, height=1, goal=(2, 0))
    model = WorldModel()  # empty: every action is unknown
    p = plan(model, env, optimism=0.5)
    assert all(p.q[((0, 0), a)] == 0.5 for a in ACTIONS)


def test_values_are_bounded_by_reward_scale():
    env = GridWorld(width=4, height=1, goal=(3, 0))
    p = plan(WorldModel().train(collect(env, 1000, seed=5)), env)
    assert all(-1.0001 <= v <= 1.0001 for v in p.values.values())


def test_plan_validates_gamma():
    import pytest

    with pytest.raises(ValueError):
        plan(WorldModel(), GridWorld(width=2, height=1, goal=(1, 0)), gamma=1.0)


def test_explanation_names_the_choice_and_values_every_action():
    env = GridWorld(width=4, height=1, goal=(3, 0))
    model = WorldModel().train(collect(env, 1000, seed=6))
    p = plan(model, env)
    text = explain_state(model, p, env, (0, 0))
    assert "plan chooses 'right'" in text
    assert all(name in text for name in ACTIONS.values())
    assert "Imagined path" in text


def test_explanation_for_terminal_cell():
    env = GridWorld(width=2, height=1, goal=(1, 0))
    model = WorldModel()
    p = plan(model, env)
    assert "terminal" in explain_state(model, p, env, (1, 0))


def test_planning_beats_random_on_default_grid():
    result = evaluate(train_steps=3000, episodes=40, seed=0)
    assert result.model_accuracy > 0.85
    assert result.planned_success > result.random_success
    assert result.planned_success >= 0.8
