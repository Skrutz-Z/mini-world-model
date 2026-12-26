"""Collect experience, train the model, plan, and compare against a random policy."""

from __future__ import annotations

import random
from dataclasses import dataclass

from world_model.env import ACTIONS, GridWorld, State, default_grid
from world_model.model import WorldModel
from world_model.planner import plan as make_plan


def collect(env: GridWorld, n_steps: int, seed: int) -> list[tuple[State, int, State, float]]:
    """Random exploration from random non-terminal start states."""
    rng = random.Random(seed)
    starts = [s for s in env.states() if not env.is_terminal(s)]
    transitions = []
    s = rng.choice(starts)
    for _ in range(n_steps):
        a = rng.randrange(len(ACTIONS))
        s2, r, done = env.step(s, a, rng)
        transitions.append((s, a, s2, r))
        s = rng.choice(starts) if done else s2
    return transitions


def run(
    env: GridWorld, choose, start: State, max_steps: int, rng: random.Random
) -> tuple[bool, int]:
    s = start
    for step in range(1, max_steps + 1):
        s, _, done = env.step(s, choose(s), rng)
        if done:
            return s == env.goal, step
    return False, max_steps


@dataclass(frozen=True)
class Evaluation:
    model_accuracy: float
    planned_success: float
    random_success: float
    planned_mean_steps: float
    train_transitions: int
    episodes: int


def evaluate(
    env: GridWorld | None = None,
    *,
    train_steps: int = 3000,
    episodes: int = 60,
    max_steps: int = 40,
    seed: int = 0,
) -> Evaluation:
    env = env or default_grid()
    train = collect(env, train_steps, seed)
    held_out = collect(env, 1000, seed + 1)
    model = WorldModel().train(train)
    accuracy = model.accuracy(held_out)
    plan = make_plan(model, env)

    rng = random.Random(seed + 2)
    starts = [s for s in env.states() if not env.is_terminal(s)]
    planned_wins, planned_steps, random_wins = 0, [], 0
    random_rng = random.Random(seed + 3)
    for _ in range(episodes):
        start = rng.choice(starts)
        ok, steps = run(
            env, lambda s: plan.policy[s], start, max_steps, random.Random(rng.random())
        )
        if ok:
            planned_wins += 1
            planned_steps.append(steps)
        ok_r, _ = run(
            env,
            lambda s: random_rng.randrange(len(ACTIONS)),
            start,
            max_steps,
            random.Random(rng.random()),
        )
        random_wins += ok_r

    mean_steps = sum(planned_steps) / len(planned_steps) if planned_steps else float("nan")
    return Evaluation(
        model_accuracy=accuracy,
        planned_success=planned_wins / episodes,
        random_success=random_wins / episodes,
        planned_mean_steps=mean_steps,
        train_transitions=len(train),
        episodes=episodes,
    )
