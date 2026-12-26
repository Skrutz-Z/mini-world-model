# mini-world-model

[![CI](https://github.com/Skrutz-Z/mini-world-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Skrutz-Z/mini-world-model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A world model is a learned picture of how an environment responds to actions.
With one, an agent can try a plan in its head before acting in the real world.
This project builds the smallest honest version of that idea:

1. **Learn** a model of a grid world from random experience.
2. **Plan inside the model**, not in the real environment.
3. **Explain** each choice: what every action is worth, how sure the model is,
   and the path it imagines.

Every part is tabular and readable, so each claim can be checked. It is not a
neural world model that learns from pixels. That would need much more compute
and a different test setup.

## Contents

- [Why it exists](#why-it-exists)
- [Architecture at a glance](#architecture-at-a-glance)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)
- [License](#license)

## Why it exists

Model-free reinforcement learning learns from trial and error in the real world,
which can be slow and risky. A model-based agent learns how the world works and
then reasons about it. The question this project answers is simple: **how much of
an agent's behaviour can come from a small learned model, and can we show why it
chose what it chose?**

The explanation part matters as much as the score. A planner that says "go down"
with no reasons is hard to trust. This one reports the value of each action, how
many times each was tried, and the path it expects.

## Architecture at a glance

```text
  real environment ──(random experience)──► transitions (s, a, s', r)
   (grid, slip,                                     │
    walls, hazards)                                 ▼
                                          WorldModel (counts)
                                     next-state distribution, mean reward,
                                     visits, confidence
                                                    │
                                                    ▼
                                    Planner: value iteration inside the model
                                    unknown (s, a) valued at an optimism bonus
                                                    │
                  ┌─────────────────────────────────┼───────────────────────┐
                  ▼                                 ▼                       ▼
          policy  s -> action            explain_state(): values,      evaluate():
          (used in the real env)         confidence, imagined path     model accuracy vs
                                                                       random baseline
```

| Layer | Module | Responsibility |
|---|---|---|
| Environment | `env.py` | Grid with walls, goal, hazards and action slip; the ground truth |
| Model | `model.py` | Learns next-state distributions and mean rewards from transitions |
| Planner | `planner.py` | Value iteration over the learned model, with optimism for unknown pairs |
| Explain | `explain.py` | Per-action values, confidence, and an imagined rollout |
| Experiment | `experiment.py` | Data collection, held-out accuracy, and planned vs random comparison |
| Interface | `cli.py` | `wm show`, `wm evaluate` and `wm explain` |

For the detailed design, data flow and known gaps, see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How it works

- **Environment.** A 6 by 6 grid. Moving into a wall keeps the agent in place.
  The goal gives +1 and ends the episode. Hazards give -1 and end it. Every
  other step costs 0.01. With `slip=0.1`, a tenth of actions are replaced by a
  random one, so the environment is stochastic.
- **Learning.** The model counts what happened for each state-action pair: which
  next state followed, and the reward. The most likely next state is the most
  common outcome. Confidence is `n / (n + 2)`, so it rises with experience.
- **Planning.** Value iteration runs over the states. For a pair the model knows,
  the value is the mean reward plus the discounted expected value of the next
  state. For a pair it has never tried, the value is a fixed optimism bonus.
  That bonus makes untested actions look worth trying, which drives exploration.
- **Explaining.** The explanation lists every action's value, how often it was
  tried, its most likely outcome and confidence, and the path the plan imagines
  by repeatedly taking the most likely next state.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Skrutz-Z/mini-world-model.git
cd mini-world-model
pip install -e ".[dev]"

wm show                  # print the grid
wm evaluate              # planned vs random success, model accuracy
wm explain --state 0,0   # why the plan moves the way it does at one cell
pytest -q
```

## Usage

```bash
wm evaluate [--train-steps N] [--episodes N] [--seed N]
wm explain --state X,Y [--train-steps N] [--seed N]
wm show
```

Example explanation at the start cell:

```text
State (0, 0): the plan chooses 'down'.

Each action, valued inside the model:
  up     value +0.496  (seen 53 times, most likely next (0, 0), confidence 96%)
  down   value +0.531  (seen 42 times, most likely next (0, 1), confidence 95%) <- chosen
  left   value +0.496  (seen 44 times, most likely next (0, 0), confidence 96%)
  right  value +0.529  (seen 48 times, most likely next (1, 0), confidence 96%)

Imagined path inside the model: (0, 0) -> (0, 1) -> ... -> (5, 5)
```

The values for "down" and "right" are close because both lead toward the
goal. "Up" and "left" hit the boundary, so they keep the agent in place.

### Use it from Python

```text
import random
from world_model import WorldModel, default_grid, explain_state, plan
from world_model.experiment import collect

env = default_grid(slip=0.1)
model = WorldModel().train(collect(env, 3000, seed=0))
p = plan(model, env)
print(explain_state(model, p, env, (0, 0)))
```

## Results

From `wm evaluate` on the default grid (3000 training transitions, 60 episodes,
seed 0):

| Measure | Result |
|---|---|
| Next-state accuracy on held-out transitions | 92.5% |
| Planned policy reaches the goal | 96.7% of episodes |
| Random policy reaches the goal | 13.3% of episodes |
| Mean steps for planned wins | 5.5 |

The 92.5% accuracy is close to the ceiling set by the environment. With 10%
slip, the most likely next state is right about 92.5% of the time, so the model
is not missing anything systematic. In a noise-free grid, the test suite checks
that the planned path matches the shortest path found by breadth-first search.

These numbers come from one small environment and one seed. They show that the
method works here, not that it generalises. Changing the grid, slip or training
budget will change them.

## Design decisions

- **Tabular, not neural.** With 36 cells and 4 actions, a count table is exact.
  A neural model would add error without adding insight at this size.
- **Optimism for unknown pairs.** An empty model should not look like a bad
  model. Giving unknown actions an optimistic value means the agent is pushed
  to test them, and planning does not lock onto the first path it has seen.
- **Explanation from the model, not the environment.** The "why" uses only what
  the model believes. That makes the explanation an honest report of the model's
  reasoning, including its gaps and its confidence.
- **Held-out accuracy.** Model quality is measured on transitions it did not
  train on, and only on pairs it has seen.
- **Random baseline in every evaluation.** A planner that beats a random policy
  shows the model is useful. A planner with 90% success alone proves little.

## Limitations

- **Tabular only.** Large or continuous state spaces need function approximation,
  which this project does not implement.
- **Single environment.** The grid is hand-built. Results do not transfer to
  other tasks without new experiments.
- **Counts, not uncertainty over dynamics.** Confidence reflects visit counts,
  not a full probability model, so it can be overconfident for rare transitions.
- **Greedy imagined path.** The rollout takes the most likely next state, so it
  does not show the spread of possible futures.
- **No replanning during execution.** The policy is fixed after planning. A
  surprise outside the model is handled only by the policy already computed.

## Project layout

```text
mini-world-model/
├── src/world_model/
│   ├── __init__.py       public API
│   ├── env.py            grid world with slip, walls and hazards
│   ├── model.py          count-based world model
│   ├── planner.py        value iteration with optimism
│   ├── explain.py        per-action explanation and imagined rollout
│   ├── experiment.py     collection, held-out accuracy, planning vs random
│   ├── cli.py            wm command
│   └── __main__.py       python -m world_model
├── tests/                environment, model, planner, explanation and CLI tests
├── docs/ARCHITECTURE.md
├── .github/workflows/ci.yml
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest -q
wm evaluate
```

CI runs lint and tests on Python 3.10 and 3.12, then the evaluation.

## Roadmap

- A stochastic experiment with several seeds and confidence intervals.
- A replanning loop that updates the model during execution.
- A second environment with a different layout, to test generalisation.
- Function approximation for larger state spaces.
- Uncertainty over transition probabilities, not just visit counts.

## License

MIT. See [LICENSE](LICENSE).
