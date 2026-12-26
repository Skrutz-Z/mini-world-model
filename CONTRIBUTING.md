# Contributing

Useful contributions include new environments that test generalisation, better
uncertainty measures, and experiments that report several seeds.

## Setup

```bash
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check src tests
ruff format --check src tests
pytest -q
wm evaluate
```

## Guidelines

- Any new result must include the seed, the training budget and a random
  baseline.
- Do not replace the held-out accuracy metric with training accuracy.
- Keep explanations derived from the model, not from the environment's hidden
  state.
- Update `docs/ARCHITECTURE.md` when you change the model, planner or the
  explanation contents.
