"""Episode metrics from the coordinator log (the proposal's evaluation list).

Per object: placed, final stability, goal error and tilt, executions and retries, plans, planning
time, drops, contact steps (``robot_collision_steps``: the arm or hand touching anything, or a finger on
the rack / table; ``forbidden_steps`` also counts the carried dish touching the rack or another dish,
which the guarded set-down does on purpose), and the stage a failure is attributed to:

* ``arrangement``: the selected goal was predicted to collide (no feasible slot left);
* ``planning``:    no motion plan was found for any grasp / goal variant;
* ``grasp``:       every execution failed before the place (lift, hold, carry, stuck on gripper);
* ``placement``:   the object was released but did not end seated at its goal;
* ``not_attempted``: the episode ended before this object (another one stuck on the gripper).

``unexecutable_good_goal`` marks objects whose goal was predicted feasible but which were
still not placed: the proposal's "good final configurations that cannot be executed".
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np

EXEC_EVENTS = ("lift", "hold", "carry", "place")


def _robot_pair(key: str) -> bool:
    """A forbidden-contact pair that involves the robot body (not the carried object touching things)."""
    a, _, b = key.partition("-")
    names = (a, b)
    if any(n.startswith("fr3_link") or n == "hand" for n in names):
        return True
    return any("finger" in n for n in names) and any(n in ("rack", "world") or n.startswith("obstacle_") for n in names)


def object_metrics(log: List[dict], oid: str, final: dict, result: Optional[dict] = None,
                   predicted_feasible: Optional[bool] = None) -> dict:
    mine = [r for r in log if r.get("object") == oid]
    placed = bool(final.get("seated")) and final.get("goal_err_mm", 1e9) < 30
    executions = [r for r in mine if r["event"] in EXEC_EVENTS and (r["event"] == "place" or not r["ok"])]
    plans = [r for r in mine if r["event"] in ("plan", "replan")]
    places = [r for r in mine if r["event"] == "place"]
    out = dict(
        placed=placed,
        stable=bool(final.get("seated")),
        goal_err_mm=final.get("goal_err_mm"),
        tilt_deg=final.get("tilt_deg"),
        executions=len(executions),
        retries=max(0, len(executions) - 1),
        first_try=placed and len(executions) == 1,
        plans=len(plans),
        plans_failed=sum(1 for r in plans if not r["ok"]),
        plan_s=round(sum(r.get("plan_s", 0.0) for r in plans), 2),
        forbidden_steps=int(sum(r.get("forbidden", 0) for r in mine)),
        robot_collision_steps=int(sum(n for r in mine for k, n in (r.get("forbidden_kinds") or {}).items()
                                      if _robot_pair(k))),
        open_touch_steps=int(sum(r.get("open_touch", 0) for r in mine)),
        drops=sum(1 for r in mine if r["event"] == "carry" and not r["ok"]),
        lift_fail=sum(1 for r in mine if r["event"] == "lift" and not r["ok"]),
        hang_putback=sum(1 for r in mine if r["event"] == "hold" and not r["ok"]),
        release_stuck=sum(1 for r in mine if r["event"] == "release" and not r["ok"]),
        predicted_feasible=predicted_feasible,
    )
    reason = (result or {}).get("reason", "") or ""
    if placed:
        stage = None
    elif predicted_feasible is False:
        stage = "arrangement"
    elif "stuck" in reason:
        stage = "grasp"
    elif places:
        stage = "placement"
    elif executions:
        stage = "grasp"
    elif result is None or not plans:
        stage = "not_attempted"     # the episode ended first (object stuck on the gripper, budget)
    else:
        stage = "planning"
    out["failure_stage"] = stage
    out["unexecutable_good_goal"] = (not placed) and predicted_feasible is True
    return out


def summarize(objects: List[dict], episodes: List[dict]) -> Dict[str, object]:
    """Aggregate per-object and per-episode metric rows."""
    n = len(objects)
    stages = {}
    for o in objects:
        st = o["failure_stage"]
        if st == "planning" and not o["plans"]:
            st = "not_attempted"            # rows written before the label existed
        if st:
            stages[st] = stages.get(st, 0) + 1
    return dict(
        episodes=len(episodes),
        episode_success=sum(1 for e in episodes if e["success"]),
        objects=n,
        placed=sum(o["placed"] for o in objects),
        first_try=sum(o["first_try"] for o in objects),
        retries_per_object=float(np.mean([o["retries"] for o in objects])) if n else 0.0,
        forbidden_steps=sum(o["forbidden_steps"] for o in objects),
        robot_collision_steps=sum(o.get("robot_collision_steps", 0) for o in objects),
        objects_with_collision=sum(1 for o in objects if o.get("robot_collision_steps", 0) > 0),
        drops=sum(o["drops"] for o in objects),
        unstable_final=sum(1 for o in objects if not o["stable"]),
        plan_s_per_episode=float(np.mean([e.get("plan_seconds", 0.0) for e in episodes])) if episodes else 0.0,
        s_per_episode=float(np.mean([e.get("seconds", 0.0) for e in episodes])) if episodes else 0.0,
        failure_stages=stages,
        unexecutable_good_goal=sum(1 for o in objects if o["unexecutable_good_goal"]),
    )


COLUMNS = [
    ("episode success", lambda s: f"{s['episode_success']}/{s['episodes']}"),
    ("objects placed", lambda s: f"{s['placed']}/{s['objects']}"),
    ("first try", lambda s: f"{s['first_try']}/{s['objects']}"),
    ("retries / object", lambda s: f"{s['retries_per_object']:.2f}"),
    ("robot collision steps (objects)", lambda s: f"{s['robot_collision_steps']} ({s['objects_with_collision']})"),
    ("all forbidden-contact steps", lambda s: str(s["forbidden_steps"])),
    ("drops", lambda s: str(s["drops"])),
    ("not stable", lambda s: str(s["unstable_final"])),
    ("failures: arrange / plan / grasp / place / not tried", lambda s: " / ".join(
        str(s["failure_stages"].get(k, 0)) for k in ("arrangement", "planning", "grasp", "placement",
                                                     "not_attempted"))),
    ("feasible goal, not executed", lambda s: str(s["unexecutable_good_goal"])),
    ("plan s / ep", lambda s: f"{s['plan_s_per_episode']:.0f}"),
    ("s / ep", lambda s: f"{s['s_per_episode']:.0f}"),
]


def markdown(rows: Iterable[tuple]) -> str:
    """``rows``: (label, summary) pairs -> markdown table with every metric column."""
    head = "| config | " + " | ".join(c for c, _ in COLUMNS) + " |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 1)]
    for label, s in rows:
        lines.append(f"| {label} | " + " | ".join(f(s) for _, f in COLUMNS) + " |")
    return "\n".join(lines)
