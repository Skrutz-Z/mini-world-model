# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-25

### Added

- Grid world with walls, goal, hazards and action slip.
- Count-based world model with next-state distributions, mean rewards and
  confidence.
- Value-iteration planner over the learned model, with an optimism bonus for
  untested actions.
- Per-decision explanations with action values, visit counts, confidence and an
  imagined rollout.
- Evaluation of held-out model accuracy and planned vs random success.
- `wm` command with `show`, `evaluate` and `explain`.
- Tests and CI on Python 3.10 and 3.12.
