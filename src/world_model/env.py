"""A small grid world with walls, a goal, hazards, and optional slippage."""

from __future__ import annotations

import random
from dataclasses import dataclass

ACTIONS = {0: "up", 1: "down", 2: "left", 3: "right"}
DELTAS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
State = tuple[int, int]
STEP_COST = -0.01


@dataclass(frozen=True)
class GridWorld:
    width: int
    height: int
    goal: State
    hazards: frozenset[State] = frozenset()
    walls: frozenset[State] = frozenset()
    slip: float = 0.0  # probability that the chosen action is replaced by a random one

    def __post_init__(self):
        if not 0 <= self.slip < 1:
            raise ValueError("slip must be in [0, 1)")
        if self.goal in self.walls or self.goal in self.hazards:
            raise ValueError("goal cannot be a wall or hazard")

    def inside(self, s: State) -> bool:
        return 0 <= s[0] < self.width and 0 <= s[1] < self.height

    def passable(self, s: State) -> bool:
        return self.inside(s) and s not in self.walls

    def states(self) -> list[State]:
        return [
            (x, y) for y in range(self.height) for x in range(self.width) if self.passable((x, y))
        ]

    def is_terminal(self, s: State) -> bool:
        return s == self.goal or s in self.hazards

    def step(self, s: State, action: int, rng: random.Random) -> tuple[State, float, bool]:
        if self.is_terminal(s):
            raise ValueError("cannot step from a terminal state")
        if self.slip and rng.random() < self.slip:
            action = rng.randrange(len(ACTIONS))
        dx, dy = DELTAS[action]
        candidate = (s[0] + dx, s[1] + dy)
        nxt = candidate if self.passable(candidate) else s
        if nxt == self.goal:
            return nxt, 1.0, True
        if nxt in self.hazards:
            return nxt, -1.0, True
        return nxt, STEP_COST, False

    def render(self, marks: dict[State, str] | None = None) -> str:
        marks = marks or {}
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                s = (x, y)
                if s in marks:
                    row.append(marks[s])
                elif s in self.walls:
                    row.append("#")
                elif s == self.goal:
                    row.append("G")
                elif s in self.hazards:
                    row.append("X")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)


def default_grid(slip: float = 0.1) -> GridWorld:
    """A 6 by 6 grid with a wall between start and goal, and two hazards."""
    return GridWorld(
        width=6,
        height=6,
        goal=(5, 5),
        hazards=frozenset({(4, 2), (2, 5)}),
        walls=frozenset({(2, 0), (2, 1), (2, 2), (2, 3)}),
        slip=slip,
    )
