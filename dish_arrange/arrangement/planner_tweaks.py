"""Overrides of ``dish_arrange.planning`` behaviour for the face-down rack demo, PENDING SOUMYA'S REVIEW.

Nothing in ``planning/`` is edited; this module either monkeypatches one module attribute
(``install``) or offers a variant of ``plan_pick_place`` with the same signature. Each change is
a measured fix for a failure of ``scripts/test_flip_grasps.py`` (2026-11-20, see the report in the
feed post / ``out/test_flip_grasps_v2.json``):

1. **Squeeze** (``pinch_opening_v``): ``pick_place.pinch_opening`` squeezes a non-catalog bowl or
   plate rim only 0.4 mm past contact (~3 N); a 0.3 kg dish hanging 8-10 cm off a thin wall then
   rotates 13-22° in the hand. Rim pinches of ``bowl``/``plate`` assets are commanded
   ``RIM_SQUEEZE`` past contact (the gripper ctrl is clipped at 0, so at most half the wall:
   2.5 mm for the 5 mm bowl wall, 2.0 mm for the 4 mm plate wall). Mugs, cups, catalog utensils
   and side grasps keep the planner's value.
2. **Approach along the grasp axis** (``plan_pick_place_v``): a horizontal handle pinch (and any
   grasp whose approach is not steeply down) is approached from ``BACKOFF`` behind the grasp along
   the TCP -z axis and moved in on a Cartesian line, instead of descending vertically from 10 cm
   above (the hand/link7 swept a neighbouring mug 13 cm away).
3. **Higher hover for leaning dishes**: ``HOVER_Z_LEAN`` above the target instead of 12 cm, so the
   tilted hand clears the tines before the descent (12 cm hover IK collided with the rack).
4. **Retreat**: after the release, back out ``BACKOFF`` along the TCP -z axis (vertical component
   clamped to >= 0, i.e. never toward the rack) on a Cartesian line, then a strict RRT-Connect segment
   with ``PLAN_MARGIN`` clearance to the hover configuration. The original straight joint-space
   retreat to the hover swept the rack for lean releases, and for a bowl dropped from 11 cm it was a
   1 cm move that left the inner finger under the dish (which then rotated back onto it).
6. **Fast release for leaning dishes** (``OPEN_STEPS_LEAN``): over the planner's 40-waypoint opening a
   loosening pinch lets the dish swing about the pads toward its hanging pose before it falls
   (bowl 128 -> 76 deg, plate 108 -> 94 deg measured); the command jumps to open instead.
5. **Release hygiene**: ``hand_clearance`` = distance between the hand body (not the pads/fingers)
   and the released object at the release pose; the planner exempts palm-object contact, the
   variant fails the release when it is below ``HAND_CLEAR`` (``grasps`` re-poses such grasps).

Use: ``from dish_arrange.arrangement import planner_tweaks; planner_tweaks.install()`` (patches the
squeeze; with ``task_planner=True`` also points ``arrangement.task_plan.plan_pick_place`` at
``plan_pick_place_v`` so ``plan_task`` uses the variant unchanged).

**Planner fixes switch** (2026-11-30, ``planner_fixes.py``, notes in ``PLANNER_FIXES.md``): environment variable
``DISH_PLANNER_FIX`` ("0" default: the behaviour above, unchanged code path ``_plan_pick_place_v0``; "1": relaxed
hand clearance and IK acceptance, multi-direction descent/approach/retreat, tube-RRT descent fallback), read once
at import into ``FIXES``; ``set_fixes(on)`` flips it at run time. ``DISH_PLANNER_FIX_LOG=<path>`` appends one JSON
line per pick-and-place call (and per ``plan_task``) in either state; it only reads results.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import mujoco
import numpy as np

from ..contracts import GRIPPER_OPEN, MotionResult, mat_to_quat
from ..ik import solve_ik
from ..planning import pick_place as pp
from ..planning.pick_place import (APPROACH_Z, CLOSE_STEPS, FINE_STEP, HOVER_Z, OPEN_STEPS, PLACE_Z, PLAN_MARGIN,
                                   SETTLE_STEPS, hold_gripper, ik_to_tcp, join_paths, lift_pose, plan_segment,
                                   pre_grasp_opening, straight_blocked)
from ..planning.rrt import densify_path

RIM_SQUEEZE = {"bowl": 0.0025, "plate": 0.0025}   # m past contact per finger (clipped at half the wall)
BACKOFF = 0.08            # approach / retreat distance along the TCP z axis
HOVER_Z_LEAN = 0.20       # hover above a leaning target (bowls, plates)
HAND_CLEAR = 0.005        # hand body to released object at the release pose
LINE_STEP = 0.01          # Cartesian line resolution (m)
OPEN_STEPS_LEAN = 2       # waypoints for the release opening of a leaning dish (planner: OPEN_STEPS = 40)
MAX_DQ = 0.25             # rad between consecutive line waypoints (else the IK changed branch)

_ORIG_PINCH = pp.pinch_opening
FIXES = os.environ.get("DISH_PLANNER_FIX", "0").strip() == "1"     # planner_fixes on/off (module docstring)


def set_fixes(on: bool) -> None:
    """Switch the planner fixes (``planner_fixes.plan_pick_place_f``) on or off for later calls."""
    global FIXES
    FIXES = bool(on)


# ----------------------------------------------------------------------------- 1. squeeze
def pinch_opening_v(env, grasp) -> float:
    asset = env.assets[grasp.object_id]
    squeeze = RIM_SQUEEZE.get(asset.kind)
    if squeeze is None or grasp.name.startswith("side") or "wall_normal" in asset.meta:
        return _ORIG_PINCH(env, grasp)
    wall = float(asset.meta.get("wall", 0.004))
    return float(np.clip(wall / 2.0 - squeeze, 0.0, GRIPPER_OPEN))


def install(task_planner: bool = False, squeeze_mm: Optional[float] = None):
    """Patch ``planning.pick_place.pinch_opening`` (module attribute; ``plan_pick_place`` and
    ``plan_place`` look it up by global name). ``squeeze_mm`` overrides ``RIM_SQUEEZE`` for both
    kinds. ``task_planner`` also makes ``arrangement.task_plan.plan_task`` call ``plan_pick_place_v``."""
    if squeeze_mm is not None:
        for k in RIM_SQUEEZE:
            RIM_SQUEEZE[k] = squeeze_mm / 1000.0
    pp.pinch_opening = pinch_opening_v
    if task_planner:
        from . import task_plan
        task_plan.plan_pick_place = plan_pick_place_v
        if os.environ.get("DISH_PLANNER_FIX_LOG") and task_plan.plan_task is not _logged_plan_task:
            _ORIG_PLAN_TASK[:] = [task_plan.plan_task]
            task_plan.plan_task = _logged_plan_task


_ORIG_PLAN_TASK = []


def _logged_plan_task(*args, **kwargs):
    """``task_plan.plan_task`` bracketed by log lines (``DISH_PLANNER_FIX_LOG``); behaviour unchanged."""
    from . import planner_fixes
    planner_fixes.log_event(dict(event="plan_task_begin", fix=FIXES))
    plan = _ORIG_PLAN_TASK[0](*args, **kwargs)
    b = plan.blame
    planner_fixes.log_event(dict(event="plan_task_end", fix=FIXES, complete=bool(plan.complete),
                                 committed=[s.object_id for s in plan.steps],
                                 blame=None if b is None else dict(object=b.object_id, phase=b.phase, reason=b.reason)))
    return plan


def uninstall():
    pp.pinch_opening = _ORIG_PINCH
    from . import task_plan
    task_plan.plan_pick_place = pp.plan_pick_place
    if _ORIG_PLAN_TASK:
        task_plan.plan_task = _ORIG_PLAN_TASK[0]


# ----------------------------------------------------------------------------- helpers
def is_lean(env, oid: str) -> bool:
    from . import policy
    return policy.target_mode(env.assets[oid]).leaning          # "lean" (about rack x) or "lean_y"


def hover_z_for(env, oid: str) -> float:
    return HOVER_Z_LEAN if is_lean(env, oid) else HOVER_Z


def hand_clearance(env, oid: str, distmax: float = 0.02) -> float:
    """Smallest distance between the hand body (palm; not the fingers/pads) and ``oid`` in the current
    state, up to ``distmax``. Uses MuJoCo contacts with the robot geoms' margin raised to ``distmax``
    (``env.collision_margin_ctx``; ``mj_geomDistance`` returned 0 for distant mesh pairs here)."""
    with env.collision_margin_ctx(distmax):
        mujoco.mj_forward(env.model, env.data)
        best = distmax
        for c in env.get_contacts():
            if {c["body1"], c["body2"]} == {"hand", oid}:
                best = min(best, float(c["dist"]))
    return best


def cartesian_line(env, q_start, T_from, T_to, gripper, phase, held_object=None, T_obj_tcp=None,
                   strict=False, ignore_finger_table=False, step=FINE_STEP) -> MotionResult:
    """Joint path moving the TCP on the straight line ``T_from`` -> ``T_to`` (orientation of ``T_to``),
    chained IK from ``q_start``; every joint segment is collision-checked like ``plan_segment``'s
    straight moves. Fails on IK failure or a branch jump (> ``MAX_DQ`` between waypoints)."""
    p0, p1 = T_from[:3, 3], T_to[:3, 3]
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / LINE_STEP)))
    quat = mat_to_quat(T_to[:3, :3])
    qs = [np.asarray(q_start, dtype=np.float64)]
    state = env.get_state()
    try:
        for k in range(1, n + 1):
            p = p0 + (p1 - p0) * k / n
            q, ok, pe, re = solve_ik(env.model, env.data, p, target_quat=quat, q0=qs[-1], n_restarts=3)
            if not ok or np.max(np.abs(q - qs[-1])) > MAX_DQ:
                return MotionResult(status="ik_failed", phase=phase,
                                    reason=f"{phase}: Cartesian line IK at {k}/{n} (pos {pe * 1000:.1f} mm)")
            qs.append(q)
    finally:
        env.set_state(state)
    for qa, qb in zip(qs[:-1], qs[1:]):
        if straight_blocked(env, qa, qb, gripper, held_object, T_obj_tcp, ignore_finger_table=ignore_finger_table,
                            strict=strict):
            return MotionResult(status="collision", phase=phase, reason=f"{phase}: Cartesian line collides")
    path = densify_path(qs, step)
    return MotionResult(status="success", joint_traj=path, gripper_cmds=np.full(len(path), gripper), phase=phase,
                        extra={"q_end": qs[-1]})


def _backoff_pose(T: np.ndarray, length: float, clamp_down: bool = True) -> np.ndarray:
    """``T`` moved ``length`` along its -z (approach) axis; ``clamp_down`` removes any downward component."""
    d = -T[:3, 2].copy()
    if clamp_down:
        d[2] = max(0.0, d[2])
    nrm = float(np.linalg.norm(d))
    out = T.copy()
    if nrm > 1e-9:
        out[:3, 3] += length * d / nrm
    return out


# ----------------------------------------------------------------------------- 2-5. variant planner
def plan_pick_place_v(env, grasp, placement, seed: int = 0, planner: str = "rrt", place_z: float = PLACE_Z,
                      hover_z: Optional[float] = None, backoff: float = BACKOFF,
                      check_hand: bool = True) -> MotionResult:
    """``planning.pick_place.plan_pick_place`` with the approach, hover, release check and retreat
    changes listed in the module docstring. Same phases, result layout and ``extra`` keys.
    With ``FIXES`` on, ``planner_fixes.plan_pick_place_f`` instead (same signature and result layout, plus
    ``extra["fix"]``)."""
    if FIXES:
        from . import planner_fixes
        res = planner_fixes.plan_pick_place_f(env, grasp, placement, seed=seed, planner=planner, place_z=place_z,
                                              hover_z=hover_z, backoff=backoff, check_hand=check_hand)
    else:
        res = _plan_pick_place_v0(env, grasp, placement, seed=seed, planner=planner, place_z=place_z,
                                  hover_z=hover_z, backoff=backoff, check_hand=check_hand)
    if os.environ.get("DISH_PLANNER_FIX_LOG"):
        from . import planner_fixes
        planner_fixes.log_call(env, grasp, seed, res, FIXES)
    return res


def _plan_pick_place_v0(env, grasp, placement, seed: int = 0, planner: str = "rrt", place_z: float = PLACE_Z,
                        hover_z: Optional[float] = None, backoff: float = BACKOFF,
                        check_hand: bool = True) -> MotionResult:
    """The variant planner as of 2026-11-20 (``DISH_PLANNER_FIX=0``)."""
    if placement.object_id != grasp.object_id:
        return MotionResult(status="unreachable", phase="approach", reason="grasp and placement name different objects")
    oid = grasp.object_id
    state = env.get_state()
    t0 = time.perf_counter()
    hover_z = hover_z_for(env, oid) if hover_z is None else hover_z
    lean = is_lean(env, oid)
    try:
        T_grasp = grasp.tcp_in_world(env.T_world_obj(oid))
        az = float(T_grasp[2, 2])
        approach_line = az > -0.5                 # horizontal-ish grasp: come in along its own axis
        T_approach = T_grasp.copy()
        if approach_line:
            T_approach = _backoff_pose(T_grasp, backoff, clamp_down=False)
            T_approach[2, 3] = max(T_approach[2, 3], T_grasp[2, 3])     # never come in from below
        elif az > -0.97:
            T_approach[:3, 3] = T_grasp[:3, 3] - APPROACH_Z * T_grasp[:3, 2] / -az
        else:
            T_approach[2, 3] += APPROACH_Z
        T_lift = lift_pose(env, oid, T_grasp)
        T_place = grasp.tcp_in_world(placement.T_world_obj)
        T_hover = T_place.copy()
        T_hover[2, 3] += hover_z
        T_down = T_place.copy()
        T_down[2, 3] += place_z

        pinch = pp.pinch_opening(env, grasp)
        pre = pre_grasp_opening(grasp)
        targets = {}
        plan = (("grasp", T_grasp, "current"), ("approach", T_approach, "grasp"), ("lift", T_lift, "grasp"),
                ("release", T_down, "lift"), ("transport", T_hover, "release"))
        for name, T, seed_from in plan:
            carrying = name in ("lift", "transport", "release")
            q_seed = env.arm_q.copy() if seed_from == "current" else targets[seed_from]
            q, ok, pos_err, rot_err = ik_to_tcp(
                env, T, q_seed, gripper=pinch if carrying else pre,
                held_object=oid if carrying else None, T_obj_tcp=grasp.T_obj_tcp if carrying else None,
                seed=seed, margin=PLAN_MARGIN if name in ("approach", "transport") else 0.0)
            if not ok and name == "approach" and approach_line:
                # Back-off pose out of reach: the planner's vertical pre-grasp instead.
                T_approach = T_grasp.copy()
                T_approach[2, 3] += APPROACH_Z
                approach_line = False
                q, ok, pos_err, rot_err = ik_to_tcp(env, T_approach, q_seed, gripper=pre, seed=seed, margin=PLAN_MARGIN)
            if not ok:
                return MotionResult(status="ik_failed", phase=name,
                                    reason=f"{name}: IK pos {pos_err * 1000:.1f} mm, rot {rot_err:.3f} rad")
            targets[name] = q

        # 5. release hygiene: the open hand at the release pose must not touch the released object.
        T_obj_rel = placement.T_world_obj.copy()
        T_obj_rel[2, 3] += place_z
        env.set_arm_q(targets["release"])
        env.set_gripper(pre)
        env.set_object_T(oid, T_obj_rel)
        clear = hand_clearance(env, oid)
        env.set_state(state)
        if check_hand and clear < HAND_CLEAR:
            return MotionResult(status="collision", phase="release",
                                reason=f"release: hand body {clear * 1000:.1f} mm from the object (< {HAND_CLEAR * 1000:.0f})")

        pieces = []
        with env.collision_margin_ctx(PLAN_MARGIN):
            approach = plan_segment(env, targets["approach"], env.arm_q, pre, "approach", seed, planner=planner,
                                    strict=True)
        if not approach.ok:
            return approach
        pieces.append((approach.joint_traj, approach.gripper_cmds))
        pieces.append(hold_gripper(targets["approach"], pre, pre, SETTLE_STEPS))

        strict_descent = "wall_normal" in env.assets[oid].meta
        if approach_line:
            grasp_move = cartesian_line(env, targets["approach"], T_approach, T_grasp, pre, "grasp",
                                        strict=strict_descent)
            if grasp_move.ok:
                targets["grasp"] = grasp_move.extra["q_end"]
        else:
            grasp_move = plan_segment(env, targets["grasp"], targets["approach"], pre, "grasp", seed + 1,
                                      straight=True, step=FINE_STEP, strict=strict_descent)
        if not grasp_move.ok:
            return grasp_move
        pieces.append((grasp_move.joint_traj, grasp_move.gripper_cmds))
        pieces.append(hold_gripper(targets["grasp"], pre, pre, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["grasp"], pre, pinch, CLOSE_STEPS))

        lift = plan_segment(env, targets["lift"], targets["grasp"], pinch, "lift", seed + 2, held_object=oid,
                            T_obj_tcp=grasp.T_obj_tcp, ignore_finger_table=True)
        if not lift.ok:
            return lift
        pieces.append((lift.joint_traj, lift.gripper_cmds))
        held_check = len(join_paths(pieces)[0])

        with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
            transport = plan_segment(env, targets["transport"], targets["lift"], pinch, "transport", seed + 3,
                                     held_object=oid, T_obj_tcp=grasp.T_obj_tcp, planner=planner)
        if not transport.ok:
            return transport
        pieces.append((transport.joint_traj, transport.gripper_cmds))

        # Descent: a Cartesian (vertical) line, falling back to the planner's straight joint move.
        release = cartesian_line(env, targets["transport"], T_hover, T_down, pinch, "release", held_object=oid,
                                 T_obj_tcp=grasp.T_obj_tcp)
        if release.ok:
            targets["release"] = release.extra["q_end"]
        else:
            release = plan_segment(env, targets["release"], targets["transport"], pinch, "release", seed + 4,
                                   held_object=oid, T_obj_tcp=grasp.T_obj_tcp, straight=True, step=FINE_STEP)
            if not release.ok:
                return release
        pieces.append((release.joint_traj, release.gripper_cmds))
        pieces.append(hold_gripper(targets["release"], pinch, pinch, SETTLE_STEPS))
        # 6. fast release for leaning dishes: a slow opening lets the dish swing about the pinch toward
        # hanging (bowl 128 -> 76 deg, plate 108 -> 94 deg measured) before it lets go.
        open_steps = OPEN_STEPS_LEAN if lean else OPEN_STEPS
        pieces.append(hold_gripper(targets["release"], pinch, pre, open_steps))
        pieces.append(hold_gripper(targets["release"], pre, pre, SETTLE_STEPS))

        # 4. retreat: back out along -approach (never down), then RRT to the hover configuration.
        env.set_object_T(oid, placement.T_world_obj)
        retreat = _plan_retreat(env, targets, T_down, pre, seed + 5, planner, backoff)
        if not retreat.ok:
            return retreat
        pieces.extend(retreat.extra["pieces"])
        targets["retreat"] = retreat.extra["q_end"]

        traj, grips = join_paths(pieces)
        return MotionResult(status="success", joint_traj=traj, gripper_cmds=grips, phase="retreat",
                            extra={"plan_s": time.perf_counter() - t0, "samples": int(len(traj)), "targets": targets,
                                   "held_check": held_check, "hand_clearance": clear, "pinch": pinch,
                                   "retreat_mode": retreat.extra["mode"]})
    finally:
        env.set_state(state)


def _plan_retreat(env, targets, T_down, pre, seed, planner, backoff) -> MotionResult:
    """Back-off line + strict RRT to ``targets['transport']``; caller has put the object at its target."""
    # Back-off candidates in order: along -approach (vertical part clamped >= 0), the same at half
    # length, then 45 deg between that and straight up, then straight up (a rolled plate pinch near
    # the reach limit fails the horizontal one).
    d = -T_down[:3, 2].copy()
    d[2] = max(0.0, d[2])
    d /= max(np.linalg.norm(d), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    diag = (d + up) / max(np.linalg.norm(d + up), 1e-9)
    back = None
    for direction, length in ((d, backoff), (d, backoff / 2), (diag, backoff), (up, backoff)):
        T_back = T_down.copy()
        T_back[:3, 3] += length * direction
        cand = cartesian_line(env, targets["release"], T_down, T_back, pre, "retreat")
        if cand.ok:
            back = cand
            break
        back = back or cand
    if not back.ok:
        return back
    pieces = [(back.joint_traj, back.gripper_cmds)]
    q_back = back.extra["q_end"]
    q_goal = targets["transport"]
    with env.collision_margin_ctx(PLAN_MARGIN):
        rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=True)
    mode = "backoff+rrt"
    if not rrt.ok:
        # The back-off end can sit within PLAN_MARGIN of the rack/object: rise 5 cm first.
        T_up = T_back.copy()
        T_up[2, 3] += 0.05
        up = cartesian_line(env, q_back, T_back, T_up, pre, "retreat")
        if up.ok:
            pieces.append((up.joint_traj, up.gripper_cmds))
            q_back = up.extra["q_end"]
            with env.collision_margin_ctx(PLAN_MARGIN):
                rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=True)
            mode = "backoff+up+rrt"
        if not rrt.ok:
            rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=False)
            mode += "(no margin)"
    if not rrt.ok:
        return rrt
    pieces.append((rrt.joint_traj, rrt.gripper_cmds))
    return MotionResult(status="success", phase="retreat", extra={"pieces": pieces, "q_end": q_goal, "mode": mode})
