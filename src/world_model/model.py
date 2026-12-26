"""A count-based world model. It learns next-state distributions and mean rewards."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from world_model.env import State


class WorldModel:
    def __init__(self):
        self._next: dict[tuple[State, int], Counter] = defaultdict(Counter)
        self._reward_sum: dict[tuple[State, int], float] = defaultdict(float)

    def update(self, s: State, a: int, s2: State, reward: float) -> None:
        self._next[(s, a)][s2] += 1
        self._reward_sum[(s, a)] += reward

    def train(self, transitions: Iterable[tuple[State, int, State, float]]) -> WorldModel:
        for s, a, s2, r in transitions:
            self.update(s, a, s2, r)
        return self

    def visits(self, s: State, a: int) -> int:
        return sum(self._next[(s, a)].values()) if (s, a) in self._next else 0

    def known(self, s: State, a: int) -> bool:
        return self.visits(s, a) > 0

    def confidence(self, s: State, a: int) -> float:
        """Rises towards 1 with more visits: n / (n + 2)."""
        n = self.visits(s, a)
        return n / (n + 2)

    def next_distribution(self, s: State, a: int) -> dict[State, float]:
        counts = self._next.get((s, a))
        if not counts:
            return {}
        total = sum(counts.values())
        return {s2: c / total for s2, c in counts.items()}

    def mean_reward(self, s: State, a: int) -> float:
        n = self.visits(s, a)
        return self._reward_sum[(s, a)] / n if n else 0.0

    def most_likely_next(self, s: State, a: int) -> State | None:
        counts = self._next.get((s, a))
        return counts.most_common(1)[0][0] if counts else None

    def accuracy(self, transitions: Iterable[tuple[State, int, State, float]]) -> float:
        """Share of held-out transitions where the most likely predicted next state is right."""
        scored = correct = 0
        for s, a, s2, _ in transitions:
            if not self.known(s, a):
                continue
            scored += 1
            correct += self.most_likely_next(s, a) == s2
        return correct / scored if scored else 0.0
