"""Open-loop whole-task planner and executor.

Given a complete arrangement (per object: a target world pose and a ranked list of grasps) and
an order, every pick-and-place is planned BEFORE anything moves. Object k is planned in a
"planning world": the initial scene with objects 1..k-1 teleported to their planned poses and
settled. The per-object trajectories are concatenated and executed once, with no replanning;
the resulting pose drift is measured against the planned settled poses.

Failures are returned as structured ``Blame`` objects indicating whether the failure occurred
during pickup/grasp, placement/release, or settling.
"""
from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import Grasp, MotionResult, Placement
from ..planning.pick_place import PLACE_Z, plan_pick_place
from . import policy

# plan_pick_place phases, in execution order; a failure further along the list "got furthest".
PHASES = ("approach", "grasp", "lift", "transport", "release", "retreat")
GRASP_PHASES = ("approach", "grasp", "lift")          # the object is not yet safely in the hand
STEPS_PER_WAYPOINT = 4                                # same servo rate as the closed-loop coordinator
SETTLE_AFTER = 500


@dataclass
class Blame:
    object_id: str
    phase: str            # plan_pick_place phase, or "settle" for an unstable / wrongly oriented pose
    reason: str
    kind: str             # "grasp" | "pose" | "unstable"
    grasp: str = ""       # name of the grasp hypothesis behind the blamed attempt
    attempts: list = field(default_factory=list)   # every (grasp, status, phase, reason) tried for the object


@dataclass
class Step:
    object_id: str
    grasp: Grasp
    placement: Placement
    result: MotionResult
    T_planned: np.ndarray     # the requested target pose
    T_settled: np.ndarray     # what the planning world committed after settling
    plan_s: float


@dataclass
class TaskPlan:
    steps: List[Step]
    joint_traj: Optional[np.ndarray]      # (T,7) over all committed steps, or None if nothing planned
    gripper_cmds: Optional[np.ndarray]    # (T,)
    order: List[str]
    planning_s: float
    blame: Optional[Blame]
    complete: bool
    initial_state: Optional[dict] = None  # env.get_state() the plan starts from (execute_task restores it)
    seed: int = 0

    @property
    def n_waypoints(self) -> int:
        return 0 if self.joint_traj is None else int(len(self.joint_traj))


def blame_kind(phase: str) -> str:
    """Which hypothesis a motion-planning failure in ``phase`` falsifies."""
    return "grasp" if phase in GRASP_PHASES else "pose"


def _phase_rank(phase: str) -> int:
    return PHASES.index(phase) if phase in PHASES else -1


def _concat(pieces: Sequence[Tuple[np.ndarray, np.ndarray]]):
    if not pieces:
        return None, None
    return (np.vstack([np.asarray(t, dtype=np.float64) for t, _ in pieces]),
            np.concatenate([np.asarray(g, dtype=np.float64) for _, g in pieces]))


def plan_task(env, specs: List[Tuple[Placement, List[Grasp]]], seed: int = 0, max_grasps: int = 3,
              orientation_ok: Callable = policy.orientation_ok, settle_steps: int = 800,
              place_z_for: Optional[Callable] = None, max_up_for: Optional[Callable] = None,
              verbose: bool = False, reorder: bool = True) -> TaskPlan:
    """Plan every pick-and-place of ``specs`` open loop. Restores ``env`` before returning.

    ``reorder``: at each step take the first pending object whose pickup (best grasps, current planning
    world) does not collide with another *pending* object; a blocked one waits until its blockers are in
    the rack (5-object staging 2026-11-20: a mug's handle pinch sweeps the wrist through the bowl staged
    behind it and brushes the other mug, so a rack-only order alone stalled on "approach: goal configuration
    is in collision"). With everything blocked the given order is kept.

    Physics runs only to settle each teleported object in the planning world; nothing is executed.
    ``orientation_ok(env, oid)`` decides whether the settled pose is the one the policy wanted
    (default: ``policy.orientation_ok``; the old face-down demo passes its own). ``place_z_for(env, oid)``
    is the release height above the target handed to ``plan_pick_place`` (a leaning bowl is
    dropped from the tine tops: ``grasps.release_offset``); default the planner's ``PLACE_Z``.
    ``max_up_for(env, oid)`` is the ``Grasp.feasible_at`` limit on the upward component of the
    approach at the target (default the contract's 0.2; the grasp families relax it per kind).
    """
    initial = env.get_state()
    t0 = time.perf_counter()
    steps: List[Step] = []
    pieces: List[Tuple[np.ndarray, np.ndarray]] = []
    blame = None
    pending = list(specs)
    k = -1
    try:
        while pending:
            k += 1
            placement, grasps = pending.pop(_next_unblocked(env, pending, max_grasps) if reorder else 0)
            oid = placement.object_id
            T_target = np.asarray(placement.T_world_obj, dtype=np.float64)
            attempts = []          # (grasp, result) of every hypothesis tried for this object
            committed = False
            for j, grasp in enumerate(list(grasps)[:max_grasps]):
                max_up = 0.2 if max_up_for is None else float(max_up_for(env, oid))
                if not grasp.feasible_at(T_target, max_up):
                    # Same T_obj_tcp at pickup and release: a hand pointing up at the target can
                    # never be executed there, so no planning budget is spent on it.
                    res = MotionResult(status="infeasible", phase="approach",
                                       reason="approach: gripper would point up at the target")
                    attempts.append((grasp, res))
                    continue
                t1 = time.perf_counter()
                # Seeds stay distinct across objects and hypotheses (plan_pick_place uses seed..seed+5).
                place_z = PLACE_Z if place_z_for is None else float(place_z_for(env, oid))
                res = plan_pick_place(env, grasp, placement, seed=seed + 10 * k + j, place_z=place_z)
                plan_s = time.perf_counter() - t1
                attempts.append((grasp, res))
                if verbose:
                    print(f"  [{oid}] grasp {grasp.name!r}: {res.status} {res.phase} {res.reason} ({plan_s:.1f}s)")
                if not res.ok:
                    continue
                # Virtual execution: the arm ends where the trajectory ends, the object is where the
                # planner put it, then physics decides where it actually rests. That settled pose is
                # the planning world for the next object and the reference for the drift measurement.
                env.set_arm_q(res.joint_traj[-1])
                env.set_gripper(float(res.gripper_cmds[-1]))
                T_settled, stable = policy.settle_in_place(env, oid, T_target, steps=settle_steps)
                oriented = bool(orientation_ok(env, oid))
                supports = env.object_supports(oid)
                if not stable or not oriented or "rack" not in supports:
                    # The motion was fine; the pose itself does not hold. Trying another grasp
                    # would reproduce the same resting pose, so this goes straight back as a pose edit.
                    why = []
                    if not stable:
                        why.append("not stable after settling")
                    if not oriented:
                        why.append(f"settled {policy.facing(env, oid)['tilt_deg']:.0f} deg, not the target orientation")
                    if "rack" not in supports:
                        why.append(f"not resting on the rack (supports={supports})")
                    blame = Blame(oid, "settle", "; ".join(why), "unstable", grasp=grasp.name,
                                  attempts=[_attempt_row(g, r) for g, r in attempts])
                    break
                steps.append(Step(oid, grasp, placement, res, T_target.copy(), T_settled, plan_s))
                pieces.append((res.joint_traj, res.gripper_cmds))
                committed = True
                break
            if blame is not None:
                break
            if not committed:
                blame = _blame_from_attempts(oid, attempts)
                break
    finally:
        env.set_state(initial)
    traj, grips = _concat(pieces)
    return TaskPlan(steps=steps, joint_traj=traj, gripper_cmds=grips,
                    order=[st.object_id for st in steps] + [p.object_id for p, _ in pending],
                    planning_s=time.perf_counter() - t0,
                    blame=blame, complete=blame is None and len(steps) == len(specs),
                    initial_state=initial, seed=seed)


def _next_unblocked(env, pending, max_grasps: int) -> int:
    """Index into ``pending`` of the first object whose pickup is not blocked by another pending object."""
    from .grasps import _ik_and_hits
    others = {p.object_id for p, _ in pending}
    for i, (placement, grasps) in enumerate(pending):
        oid = placement.object_id
        T_obj = env.T_world_obj(oid)
        for grasp in list(grasps)[:max_grasps]:
            q, _, hits = _ik_and_hits(env, grasp, T_obj, carrying=False)
            if q is None:
                continue
            blockers = {b for pair in hits for b in pair if b in others and b != oid}
            if not blockers:
                return i
    return 0


def _attempt_row(grasp, result) -> dict:
    return dict(grasp=grasp.name, status=result.status, phase=result.phase, reason=result.reason)


def _blame_from_attempts(oid: str, attempts) -> Blame:
    """Blame of the attempt that got furthest through the pick-and-place."""
    rows = [_attempt_row(g, r) for g, r in attempts]
    if not attempts:
        return Blame(oid, "approach", "no grasp candidates", "grasp", attempts=rows)
    grasp, res = max(attempts, key=lambda gr: _phase_rank(gr[1].phase))
    if all(r.status == "infeasible" for _, r in attempts):
        # No hypothesis can even point the hand down at this pose: the pose's orientation is at fault.
        return Blame(oid, "release", "every grasp would point up at the target pose", "pose",
                     grasp=grasp.name, attempts=rows)
    return Blame(oid, res.phase, res.reason or res.status, blame_kind(res.phase), grasp=grasp.name, attempts=rows)


# --------------------------------------------------------------------------- execution
class StateLog:
    """Log ``qpos`` at every control step so ``scripts/replay.py`` can play the episode anywhere
    (same npz layout as ``scripts/demo_facing_down.StateLog``)."""

    def __init__(self, env):
        self.env, self.qpos = env, []
        self._step = env.step

    def __enter__(self):
        self.qpos.append(self.env.data.qpos.copy())

        def step(*a, **k):
            obs = self._step(*a, **k)
            self.qpos.append(self.env.data.qpos.copy())
            return obs
        self.env.step = step
        return self

    def __exit__(self, *exc):
        self.env.step = self._step

    def save(self, path, cfg, seed, extra=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, qpos=np.stack(self.qpos), control_dt=self.env.control_dt,
                            scene_json=cfg.to_json(), seed=seed, extra=json.dumps(extra or {}, default=str))


def pose_drift(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
    """(position error in m, rotation angle in degrees) between two poses."""
    dpos = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    R = T_a[:3, :3].T @ T_b[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))
    return dpos, ang


def execute_task(env, plan: TaskPlan, record_path=None, hooks=(), orientation_ok: Callable = policy.orientation_ok,
                 settle_steps: int = SETTLE_AFTER) -> dict:
    """Execute the whole plan once from its initial state and measure the outcome.

    ``hooks`` are context managers entered around the execution (a viewer, a recorder);
    ``record_path`` additionally saves a ``StateLog`` npz for ``scripts/replay.py``. The env is
    left in the final state so the caller can look at (or render) it.
    """
    if plan.initial_state is not None:
        env.set_state(plan.initial_state)
    log = StateLog(env) if record_path else None
    t0 = time.perf_counter()
    with ExitStack() as stack:
        for h in list(hooks) + ([log] if log is not None else []):
            stack.enter_context(h)
        if plan.n_waypoints:
            env.follow_trajectory(plan.joint_traj, plan.gripper_cmds, steps_per_waypoint=STEPS_PER_WAYPOINT)
        env.settle(settle_steps)
    exec_s = time.perf_counter() - t0
    stability = env.check_stability([s.object_id for s in plan.steps]) if plan.steps else {}
    objects = []
    for s in plan.steps:
        oid = s.object_id
        supports = env.object_supports(oid)
        T_final = env.T_world_obj(oid)
        dpos, dang = pose_drift(s.T_settled, T_final)
        objects.append(dict(
            object=oid, grasp=s.grasp.name, slot=s.placement.slot,
            placed="rack" in supports and "finger" not in supports,
            stable=bool(stability[oid]["stable"]), orientation_ok=bool(orientation_ok(env, oid)),
            facing=policy.facing(env, oid), supports=supports,
            drift_cm=100.0 * dpos, drift_deg=dang, plan_s=s.plan_s,
        ))
    success = plan.complete and all(o["placed"] and o["stable"] and o["orientation_ok"] for o in objects)
    out = dict(
        success=success, complete=plan.complete, order=plan.order, objects=objects,
        planning_s=plan.planning_s, exec_s=exec_s,
        sim_s=plan.n_waypoints * STEPS_PER_WAYPOINT * env.control_dt + settle_steps * env.model.opt.timestep,
        n_waypoints=plan.n_waypoints,
        blame=None if plan.blame is None else dict(object=plan.blame.object_id, phase=plan.blame.phase,
                                                   kind=plan.blame.kind, reason=plan.blame.reason,
                                                   grasp=plan.blame.grasp),
    )
    if log is not None:
        log.save(record_path, env.cfg, plan.seed, extra={k: out[k] for k in ("success", "order", "objects", "blame")})
        out["recorded"] = dict(path=str(record_path), steps=len(log.qpos))
    return out
