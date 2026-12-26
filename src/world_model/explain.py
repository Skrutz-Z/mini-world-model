"""Explain a choice: what each action is worth, how sure the model is, and what it imagines."""

from __future__ import annotations

from world_model.env import ACTIONS, GridWorld, State
from world_model.model import WorldModel
from world_model.planner import Plan


def imagined_rollout(
    model: WorldModel, plan: Plan, env: GridWorld, start: State, max_steps: int = 12
) -> list[State]:
    """Follow the plan inside the model, taking the most likely next state each time."""
    path = [start]
    s = start
    for _ in range(max_steps):
        if env.is_terminal(s) or s not in plan.policy:
            break
        a = plan.policy[s]
        if not model.known(s, a):
            break
        s = model.most_likely_next(s, a)
        path.append(s)
    return path


def explain_state(model: WorldModel, plan: Plan, env: GridWorld, s: State) -> str:
    if env.is_terminal(s):
        return f"{s} is terminal, so there is no decision to explain."
    if s not in plan.policy:
        return f"{s} is not a passable cell."

    chosen = plan.policy[s]
    lines = [
        f"State {s}: the plan chooses '{ACTIONS[chosen]}'.",
        "",
        "Each action, valued inside the model:",
    ]
    for a in ACTIONS:
        q = plan.q[(s, a)]
        if model.known(s, a):
            outcome = model.most_likely_next(s, a)
            conf = model.confidence(s, a)
            detail = (
                f"seen {model.visits(s, a)} times, most likely next {outcome}, "
                f"confidence {conf:.0%}"
            )
        else:
            detail = "never tried, so valued at the optimism bonus"
        marker = " <- chosen" if a == chosen else ""
        lines.append(f"  {ACTIONS[a]:<6} value {q:+.3f}  ({detail}){marker}")

    path = imagined_rollout(model, plan, env, s)
    lines += ["", "Imagined path inside the model: " + " -> ".join(str(p) for p in path)]
    if len(path) == 1:
        lines.append(
            "The model does not yet predict a path from here; more exploration would help."
        )
    return "\n".join(lines)
