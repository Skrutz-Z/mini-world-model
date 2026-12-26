# Architecture

This document describes the components of `mini-world-model`, how a model is
learned and used, and which claims the project can and cannot support.

## Goals

- Learn a usable model of a small stochastic environment from random experience.
- Plan inside the learned model and act in the real environment.
- Report each decision with values, confidence and an imagined path.
- Measure both model accuracy and task success against a baseline.

Non-goals: neural models, pixel observations, continuous control, and online
learning during execution.

## Components

```text
+------------------------------------------------------------------+
|  cli.py   wm show | wm evaluate | wm explain                      |
+----------------------------------+-------------------------------+
                                   |
                                   v
+------------------------------------------------------------------+
|  experiment.py                                                    |
|    collect(env, n, seed)       random exploration transitions     |
|    evaluate(...)               train, held-out accuracy, runs     |
+-----------+---------------------------+--------------------------+
            |                           |
            v                           v
+-------------------------+   +--------------------------------------+
|  env.py  GridWorld      |   |  model.py  WorldModel                |
|   step(s, a, rng)       |   |   update / train (counts)            |
|   slip, walls, hazards  |   |   next_distribution, mean_reward     |
|   render                |   |   known, visits, confidence          |
+-------------------------+   |   accuracy (held-out)                |
            ^                 +------------------+-------------------+
            |                                    |
            |                                    v
            |                 +--------------------------------------+
            +-----------------|  planner.py  plan(model, env)        |
                              |   value iteration over states        |
                              |   unknown (s, a) -> optimism bonus   |
                              |   policy = argmax Q                  |
                              +------------------+-------------------+
                                                 |
                                                 v
                              +--------------------------------------+
                              |  explain.py                          |
                              |   explain_state: Q per action        |
                              |   imagined_rollout: greedy in model  |
                              +--------------------------------------+
```

## Data flow

1. **Collect.** `collect` starts at random non-terminal cells, takes random
   actions, and records `(s, a, s', r)` for each step. When an episode ends, it
   restarts from another random cell. The seed fixes the whole sequence.
2. **Learn.** `WorldModel.train` increments the count of `s'` for `(s, a)` and
   adds `r` to a running sum. Nothing else is learned. Two different sets of
   counts give two different models, which keeps the learning step easy to check.
3. **Plan.** `plan` runs value iteration over all passable states until the
   largest value change is below `1e-8`, or 500 sweeps have run. For each
   non-terminal state and action:
   - If the pair is known, `Q = mean_reward + gamma * sum p(s') V(s')`.
   - If the pair is unknown, `Q = optimism`.
   Terminal states keep value 0. The policy is the argmax of `Q`, with ties
   going to the lower action index.
4. **Act.** The evaluation runs the policy in the real environment from random
   starts and counts a success when the goal is reached within 40 steps.
5. **Explain.** `explain_state` reports each action's `Q`, the visit count,
   the most likely next state, the confidence, and a rollout from the state
   that follows the policy through the model.

## Data model

| Type | Fields | Notes |
|---|---|---|
| `GridWorld` | `width`, `height`, `goal`, `hazards`, `walls`, `slip` | Frozen; validates slip and goal |
| `WorldModel` | counts and reward sums per `(s, a)` | Mutable; `train` returns self |
| `Plan` | `values`, `q`, `policy`, `iterations` | Immutable result of one planning run |
| `Evaluation` | model accuracy, planned and random success, mean steps, sizes | Returned by `evaluate` |

## Decisions and trade-offs

| Decision | Alternative | Reason |
|---|---|---|
| Count-based model | Neural network | Exact, inspectable, and enough for 36 states |
| Value iteration | Q-learning in the real environment | Planning uses the model, so real experience is spent only once |
| Optimism for unknown pairs | Zero or random values | Drives exploration; an empty model does not look like a poor one |
| Confidence `n/(n+2)` | Bayesian posterior | Simple, monotone in visits, and easy to explain |
| Greedy imagined rollout | Sampled rollouts | Deterministic output for explanations and tests |
| Held-out accuracy | Training fit | Measures generalisation to transitions not seen in training |
| Random baseline | Absolute success only | A baseline shows whether planning adds anything |

## Known gaps

- **Tabular.** The model cannot represent unseen states, so larger grids need
  more experience, and continuous states are out of reach.
- **Visit-count uncertainty.** Confidence measures how much data exists, not the
  spread of the transition probabilities. Rare outcomes can be missed entirely.
- **Single seed by default.** Reported numbers come from one seed. The
  experiment module accepts other seeds, but the project does not yet report
  intervals across them.
- **No replanning.** The policy is fixed after planning.
- **Accuracy metric.** It counts a transition as correct when the most likely
  next state matches. It does not measure the full distribution.

## Extension points

- **Environment:** subclass or replace `GridWorld` with another `step` and
  `states`. The model and planner only need those two.
- **Model:** any class with `known`, `mean_reward`, `next_distribution` and
  `most_likely_next` can be planned over. Replace the counts with a Bayesian
  posterior or a neural predictor behind the same interface.
- **Planner:** `plan` takes `gamma` and `optimism`. A different exploration
  scheme can replace `_q_value` for unknown pairs.
- **Explanation:** `explain_state` builds text from the `Plan` and the model. It
  can be extended with more context, such as the reward of each imagined step.

## Testing strategy

- `tests/test_env_and_model.py`: walls, goals, hazards, terminal errors,
  validation, rendering, exact learning on a deterministic grid, unknown pairs,
  and confidence growth.
- `tests/test_planner_and_experiment.py`: the planned path matches breadth-first
  shortest distance on a noise-free grid, optimism for unknown actions, value
  bounds, gamma validation, explanation content, and planned success beating
  the random baseline with held-out accuracy above 0.85.
- `tests/test_cli.py`: command outputs and exit codes.
- CI runs `wm evaluate` after the tests.
