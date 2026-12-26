"""Command-line interface.

``wm evaluate`` trains and compares planning with a random policy.
``wm explain --state X,Y`` trains a model and explains the choice at a cell.
``wm show`` prints the grid.
"""

from __future__ import annotations

import argparse
import sys

from world_model.env import default_grid
from world_model.experiment import collect, evaluate
from world_model.explain import explain_state
from world_model.model import WorldModel
from world_model.planner import plan as make_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wm", description="Learn a world model and plan inside it."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", help="compare planning in the model with a random policy")
    ev.add_argument("--train-steps", type=int, default=3000)
    ev.add_argument("--episodes", type=int, default=60)
    ev.add_argument("--seed", type=int, default=0)
    ex = sub.add_parser("explain", help="explain the planned action at one cell")
    ex.add_argument("--state", required=True, help="x,y")
    ex.add_argument("--train-steps", type=int, default=3000)
    ex.add_argument("--seed", type=int, default=0)
    sub.add_parser("show", help="print the grid")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = default_grid()

    if args.command == "show":
        print(env.render())
        return 0

    if args.command == "evaluate":
        r = evaluate(env, train_steps=args.train_steps, episodes=args.episodes, seed=args.seed)
        print(f"training transitions:      {r.train_transitions}")
        print(f"next-state accuracy:       {r.model_accuracy:.1%} (held-out, known pairs)")
        print(f"planned success:           {r.planned_success:.1%} of {r.episodes} episodes")
        print(f"random success:            {r.random_success:.1%} of {r.episodes} episodes")
        if r.planned_mean_steps == r.planned_mean_steps:  # not NaN
            print(f"planned mean steps (wins): {r.planned_mean_steps:.1f}")
        return 0

    try:
        x, y = (int(v) for v in args.state.split(","))
    except ValueError:
        print("error: --state must look like x,y", file=sys.stderr)
        return 3
    if (x, y) not in env.states():
        print(f"error: {(x, y)} is not a passable cell", file=sys.stderr)
        return 3
    model = WorldModel().train(collect(env, args.train_steps, args.seed))
    plan = make_plan(model, env)
    print(env.render({(x, y): "@"}))
    print()
    print(explain_state(model, plan, env, (x, y)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
