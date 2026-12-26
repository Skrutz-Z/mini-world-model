"""Plan by value iteration inside the learned model, with optimism for unknown transitions."""

from __future__ import annotations

from dataclasses import dataclass

from world_model.env import ACTIONS, GridWorld, State
from world_model.model import WorldModel


@dataclass(frozen=True)
class Plan:
    values: dict[State, float]
    q: dict[tuple[State, int], float]
    policy: dict[State, int]
    iterations: int


def _q_value(model: WorldModel, env: GridWorld, values, s, a, gamma, optimism) -> float:
    if not model.known(s, a):
        # An unvisited action is assumed to be worth `optimism`. This makes the agent
        # try things it has not tested, instead of trusting an empty model.
        return optimism
    expected = model.mean_reward(s, a)
    for s2, p in model.next_distribution(s, a).items():
        expected += gamma * p * values.get(s2, 0.0)
    return expected


def plan(
    model: WorldModel,
    env: GridWorld,
    *,
    gamma: float = 0.95,
    optimism: float = 0.5,
    max_iterations: int = 500,
    tolerance: float = 1e-8,
) -> Plan:
    if not 0 < gamma < 1:
        raise ValueError("gamma must be in (0, 1)")
    states = env.states()
    values = {s: 0.0 for s in states}
    iterations = 0
    for sweep in range(1, max_iterations + 1):
        iterations = sweep
        delta = 0.0
        for s in states:
            if env.is_terminal(s):
                continue
            best = max(_q_value(model, env, values, s, a, gamma, optimism) for a in ACTIONS)
            delta = max(delta, abs(best - values[s]))
            values[s] = best
        if delta < tolerance:
            break

    q = {}
    policy = {}
    for s in states:
        if env.is_terminal(s):
            continue
        for a in ACTIONS:
            q[(s, a)] = _q_value(model, env, values, s, a, gamma, optimism)
        policy[s] = max(ACTIONS, key=lambda a: (q[(s, a)], -a))
    return Plan(values=values, q=q, policy=policy, iterations=iterations)
