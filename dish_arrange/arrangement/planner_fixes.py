"""Planner fixes behind ``DISH_PLANNER_FIX=1`` (see ``planner_tweaks.FIXES`` / ``set_fixes``; notes in PLANNER_FIXES.md).

``planner_tweaks.plan_pick_place_v`` dispatches here when the switch is on; with it off nothing in this
module is used except the optional call log (``DISH_PLANNER_FIX_LOG``), which only reads results.
Measured five-dish failures (2026-11-20/30) were endpoint rejections, not RRT failures:

1. **Thresholds.** ``HAND_CLEAR_FIX`` (2 mm instead of 5) for the hand-body/object clearance at the release
   pose. IK goals (approach, pre-place/transport, release) go through ``ik_goal``: the planner's ``ik_to_tcp``
   first; if it fails, or returns a configuration that the following RRT would reject (``ik_to_tcp`` returns
   its first solution with ``ok=True`` even when every retry collides: "goal configuration is in collision"),
   more IK seeds are tried and a solution is accepted with up to ``IK_POS_RELAX`` / ``IK_ROT_RELAX`` residual
   if it is collision-free under the same check the RRT applies (margin, strictness, joint-limit margin).
   Cartesian-line waypoints accept the same relaxed residual (not the final grasp waypoint).
2. **Descent.** The descent into the cell tries ``descent_dirs`` in order: vertical (the old line), along the
   TCP approach axis, and for leaning dishes the dish-plane direction and 30 deg tilts along the tine axis
   (rack y for ``lean``, rack x for ``lean_y``); each from a pre-place point at the old hover distance. The
   first line that is collision-free and whose pre-place configuration the transport RRT reaches wins.
   Fallback: ``tube_rrt``, a short RRT-Connect inside the joint box of the vertical line widened by
   ``TUBE_WIDEN``. The descent lines are checked at margin 0 (as before: the old descent was never checked at
   ``PLAN_MARGIN``; only its hover/pre-place end is, as the transport goal). ``UPPER_MARGIN`` > 0 would check
   the part of the line more than ``FINAL_ZERO_MARGIN`` above the release at that margin.
3. **Approach into the grasp** and the **retreat** get the same treatment, cheaply: the old approach first,
   then the alternatives (vertical joint line, vertical Cartesian line, along the grasp axis); the retreat
   adds the successful descent direction and the tine directions to its back-off candidates.

``result.extra["fix"]`` carries ``descent_mode``, ``approach_mode``, ``relaxed_goals`` (phase, pos mm, rot rad
of every goal accepted only under the relaxed tolerance), ``line_relaxed`` (waypoints), ``hand_clearance``;
a failure's reason ends with ``[descent: <dir>:<why> ...]`` when the descent search ran.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional, Tuple

import numpy as np

from ..contracts import HOME_Q, MotionResult, mat_to_quat
from ..ik import solve_ik
from ..planning import pick_place as pp
from ..planning.pick_place import (APPROACH_Z, CLOSE_STEPS, FINE_STEP, LIMIT_MARGIN, OPEN_STEPS, PLACE_Z,
                                   PLAN_MARGIN, SETTLE_STEPS, hold_gripper, ik_to_tcp, join_paths, lift_pose,
                                   plan_segment, pre_grasp_opening, straight_blocked)
from ..planning.rrt import densify_path, joint_limits, rrt_connect, shortcut_path
from . import planner_tweaks as pt

HAND_CLEAR_FIX = 0.002     # hand body to released object at the release pose (fixes off: pt.HAND_CLEAR = 5 mm)
IK_POS_RELAX = 0.003       # accepted IK position residual for collision-free goals (solver: 0.5 mm)
IK_ROT_RELAX = 0.02        # accepted IK rotation residual (rad; solver: 0.002)
IK_EXTRA_SEEDS = 12        # extra IK seeds when ik_to_tcp fails or returns a colliding goal
FINAL_ZERO_MARGIN = 0.03   # last part of the descent checked at margin 0
UPPER_MARGIN = 0.0         # margin above that part (0 = the old descent check; PLAN_MARGIN would be stricter)
TINE_TILT_DEG = 30.0       # descent tilted from vertical along the tine axis
TUBE_WIDEN = 0.15          # rad around the vertical line's joint box
TUBE_STEP = 0.05
TUBE_ITERS = 600
DIR_DEDUP_DEG = 8.0
# Joint-limit margin for the extra IK seeds of ``ik_goal`` (ik_to_tcp: LIMIT_MARGIN = 0.15 rad). Default unchanged;
# DISH_PLANNER_FIX_LIMIT_MARGIN=<rad> is an exploratory knob (the sub-3 mm refusals sit on a joint limit).
RESEED_LIMIT_MARGIN = float(os.environ.get("DISH_PLANNER_FIX_LIMIT_MARGIN", LIMIT_MARGIN))
UP = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- collision / IK helpers
def config_blocked(env, q, gripper, held_object=None, T_obj_tcp=None, margin: float = 0.0, strict: bool = False,
                   limit_margin: float = LIMIT_MARGIN, limit_only: bool = False) -> bool:
    """The goal check of ``ik_to_tcp`` (joint-limit margin, forbidden contacts at ``margin``) with the RRT's
    ``strict`` flag, so an accepted goal is one ``plan_to_config`` will not reject. Restores ``env``."""
    q = np.asarray(q, dtype=np.float64)
    lo, hi = env.model.jnt_range[:7].T
    if limit_margin > 0 and (np.any(q - lo < limit_margin) or np.any(hi - q < limit_margin)):
        return True
    if limit_only:
        return False
    state = env.get_state()
    try:
        with env.collision_margin_ctx(margin, extra_bodies=[held_object] if held_object else ()):
            env.set_arm_q(q)
            env.set_gripper(gripper)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            tol = env.contact_threshold()
            return any(c["dist"] <= tol for c in env.forbidden_contacts(held_object, strict=strict))
    finally:
        env.set_state(state)


def blocking_contacts(env, q, gripper, held_object=None, T_obj_tcp=None, k: int = 2) -> str:
    """The ``k`` deepest forbidden contacts at ``q`` (default margin) as "body1/body2 -1.2mm", for blame reasons."""
    state = env.get_state()
    try:
        env.set_arm_q(q)
        env.set_gripper(gripper)
        if held_object is not None:
            env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
        tol = env.contact_threshold()
        cs = sorted((c for c in env.forbidden_contacts(held_object) if c["dist"] <= tol), key=lambda c: c["dist"])
        return ", ".join(f"{c['body1']}/{c['body2']} {c['dist'] * 1000:.1f}mm" for c in cs[:k])
    finally:
        env.set_state(state)


def ik_goal(env, T, q0, phase, gripper, held_object=None, T_obj_tcp=None, seed=0, margin=0.0, strict=False,
            info: Optional[dict] = None):
    """``ik_to_tcp``, then (if it failed or its answer collides) extra seeds with the relaxed acceptance.
    Returns ``(q, ok, pos_err, rot_err)`` like ``ik_to_tcp``; when nothing collision-free is found, the
    planner's own answer is returned unchanged (so downstream failures read as before)."""
    if info is not None:
        info.pop("ik_reject", None)
    first = ik_to_tcp(env, T, q0, gripper=gripper, held_object=held_object, T_obj_tcp=T_obj_tcp, seed=seed,
                      margin=margin)
    chk = dict(gripper=gripper, held_object=held_object, T_obj_tcp=T_obj_tcp, margin=margin, strict=strict)
    if first[1] and not config_blocked(env, first[0], **chk):
        return first
    chk["limit_margin"] = RESEED_LIMIT_MARGIN
    pos, quat = T[:3, 3], mat_to_quat(T[:3, :3])
    lo, hi = env.model.jnt_range[:7].T
    rng = np.random.default_rng(seed + 7919)
    q0 = np.asarray(q0, dtype=np.float64)
    seeds = [q0, HOME_Q] + [rng.uniform(lo, hi) * 0.5 + q0 * 0.5 for _ in range(IK_EXTRA_SEEDS)]
    best = None
    rej = dict(within=0, limit=0, collision=0)
    cands = [first] if first[0] is not None else []
    for k, qs in enumerate(seeds):
        cands.append(solve_ik(env.model, env.data, pos, target_quat=quat, q0=qs, n_restarts=2))
        for c in cands:
            if c[0] is None or c[2] > IK_POS_RELAX or c[3] > IK_ROT_RELAX:
                continue
            rej["within"] += 1
            if config_blocked(env, c[0], **chk):
                rej["limit" if config_blocked(env, c[0], **dict(chk, limit_only=True)) else "collision"] += 1
                continue
            if c[1]:
                if info is not None:
                    info["ik_reseeded"] = info.get("ik_reseeded", 0) + 1
                return c
            if best is None or c[2] < best[2]:
                best = c
        cands = []
    if best is not None:
        if info is not None:
            info.setdefault("relaxed_goals", []).append([phase, round(float(best[2]) * 1000, 2),
                                                         round(float(best[3]), 4)])
        return best[0], True, best[2], best[3]
    if info is not None:
        info["ik_reject"] = rej
        info.setdefault("ik_rejects", []).append([phase, rej["within"], rej["limit"], rej["collision"]])
    return first


def _ik_fail(phase, pe, re, info) -> MotionResult:
    """IK failure result; notes why solutions within the relaxed tolerance were refused (``ik_goal``)."""
    reason = f"{phase}: IK pos {pe * 1000:.1f} mm, rot {re:.3f} rad"
    rej = (info or {}).get("ik_reject")
    if rej and rej["within"]:
        reason += f" (relaxed: {rej['within']} within tol, {rej['limit']} at joint-limit margin, {rej['collision']} colliding)"
    return MotionResult(status="ik_failed", phase=phase, reason=reason)


def line_f(env, q_start, T_from, T_to, gripper, phase, held_object=None, T_obj_tcp=None, strict=False,
           relax_end=True, step=FINE_STEP, info: Optional[dict] = None) -> MotionResult:
    """``planner_tweaks.cartesian_line`` with waypoints accepted at the relaxed IK residual (the last one only
    if ``relax_end``) and, if ``UPPER_MARGIN`` > 0, segments more than ``FINAL_ZERO_MARGIN`` from ``T_to``
    checked at that margin."""
    p0, p1 = T_from[:3, 3], T_to[:3, 3]
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / pt.LINE_STEP)))
    quat = mat_to_quat(T_to[:3, :3])
    qs = [np.asarray(q_start, dtype=np.float64)]
    dists = [float(np.linalg.norm(p1 - p0))]
    n_relaxed = 0
    state = env.get_state()
    try:
        for k in range(1, n + 1):
            p = p0 + (p1 - p0) * k / n
            q, ok, pe, re = solve_ik(env.model, env.data, p, target_quat=quat, q0=qs[-1], n_restarts=3)
            if not (ok and np.max(np.abs(q - qs[-1])) <= pt.MAX_DQ):
                if k == n and not relax_end:
                    return MotionResult(status="ik_failed", phase=phase,
                                        reason=f"{phase}: Cartesian line IK at {k}/{n} (pos {pe * 1000:.1f} mm)")
                q, ok, pe, re = solve_ik(env.model, env.data, p, target_quat=quat, q0=qs[-1], n_restarts=1)
                if pe > IK_POS_RELAX or re > IK_ROT_RELAX or np.max(np.abs(q - qs[-1])) > pt.MAX_DQ:
                    return MotionResult(status="ik_failed", phase=phase,
                                        reason=f"{phase}: Cartesian line IK at {k}/{n} (pos {pe * 1000:.1f} mm)")
                n_relaxed += 0 if ok else 1
            qs.append(q)
            dists.append(float(np.linalg.norm(p1 - p)))
    finally:
        env.set_state(state)
    for i, (qa, qb) in enumerate(zip(qs[:-1], qs[1:])):
        if UPPER_MARGIN > 0 and dists[i] > FINAL_ZERO_MARGIN:
            with env.collision_margin_ctx(UPPER_MARGIN, extra_bodies=[held_object] if held_object else ()):
                hit = straight_blocked(env, qa, qb, gripper, held_object, T_obj_tcp, strict=strict)
        else:
            hit = straight_blocked(env, qa, qb, gripper, held_object, T_obj_tcp, strict=strict)
        if hit:
            return MotionResult(status="collision", phase=phase, reason=f"{phase}: Cartesian line collides")
    if info is not None and n_relaxed:
        info["line_relaxed"] = info.get("line_relaxed", 0) + n_relaxed
    path = densify_path(qs, step)
    return MotionResult(status="success", joint_traj=path, gripper_cmds=np.full(len(path), gripper), phase=phase,
                        extra={"q_end": qs[-1]})


def tube_rrt(env, q_a, q_b, gripper, phase, seed, held_object=None, T_obj_tcp=None) -> MotionResult:
    """RRT-Connect confined to the joint box of ``q_a``-``q_b`` widened by ``TUBE_WIDEN`` (clipped to the joint
    limits), margin 0 (the default), the planner's forbidden-contact check (``straight_blocked``)."""
    lo_r, hi_r = joint_limits(env.model)
    q_a, q_b = np.asarray(q_a, dtype=np.float64), np.asarray(q_b, dtype=np.float64)
    lo = np.maximum(np.minimum(q_a, q_b) - TUBE_WIDEN, lo_r)
    hi = np.minimum(np.maximum(q_a, q_b) + TUBE_WIDEN, hi_r)

    def seg(qa, qb):
        return straight_blocked(env, qa, qb, gripper, held_object, T_obj_tcp, strict=True)

    rng = np.random.default_rng(seed)
    path, it = rrt_connect(q_a, q_b, seg, lo, hi, step=TUBE_STEP, max_iter=TUBE_ITERS, rng=rng)
    if path is None:
        return MotionResult(status="unreachable", phase=phase,
                            reason=f"{phase}: tube RRT gave up after {it['iterations']} iterations")
    path = densify_path(shortcut_path(path, seg, rng, 50), FINE_STEP)
    return MotionResult(status="success", joint_traj=path, gripper_cmds=np.full(len(path), gripper), phase=phase,
                        extra={"q_end": q_b, "tube_iters": it["iterations"]})


def _angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def _dedup(dirs):
    out = []
    for name, d in dirs:
        d = np.asarray(d, dtype=np.float64)
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-9:
            continue
        d = d / nrm
        if all(_angle_deg(d, e) > DIR_DEDUP_DEG for _, e in out):
            out.append((name, d))
    return out


def tine_dirs(env, oid, T_obj_target) -> List[Tuple[str, np.ndarray]]:
    """Leaning dishes: the dish-plane direction (perpendicular to the tilt axis, pointing up) and vertical tilted
    ``TINE_TILT_DEG`` both ways along the tine axis: rack y for ``lean`` (tilt about rack x), rack x for
    ``lean_y`` (tilt about rack y). Empty for dishes that do not lean and have no ``wall_normal``."""
    from . import policy
    asset = env.assets[oid]
    mode = policy.target_mode(asset)
    if not (mode.leaning or "wall_normal" in asset.meta):
        return []
    R = env.cfg.rack.T_world_rack()[:3, :3]
    if mode.name == "lean_y":
        axis, h = R[:, 1], R[:, 0]
    else:
        axis, h = R[:, 0], R[:, 1]
    out = []
    u = np.cross(axis, np.asarray(T_obj_target)[:3, 2])
    if u[2] < 0:
        u = -u
    if np.linalg.norm(u) > 1e-6 and u[2] / np.linalg.norm(u) > 0.1:
        out.append(("tine_plane", u))
    c, s = np.cos(np.radians(TINE_TILT_DEG)), np.sin(np.radians(TINE_TILT_DEG))
    out += [("tine+", c * UP + s * h), ("tine-", c * UP - s * h)]
    return out


def descent_dirs(env, oid, T_down, T_obj_target) -> List[Tuple[str, np.ndarray]]:
    """Unit directions from the release TCP pose to the pre-place point, in the order tried."""
    dirs = [("vertical", UP)]
    a = -T_down[:3, 2]
    if a[2] >= -0.05:                      # along the approach axis, never from below
        dirs.append(("approach_axis", a))
    dirs += tine_dirs(env, oid, T_obj_target)
    return _dedup(dirs)


# ----------------------------------------------------------------------------- variant planner (fixes on)
def plan_pick_place_f(env, grasp, placement, seed: int = 0, planner: str = "rrt", place_z: float = PLACE_Z,
                      hover_z: Optional[float] = None, backoff: float = pt.BACKOFF,
                      check_hand: bool = True) -> MotionResult:
    info = dict(fix=True, relaxed_goals=[], line_relaxed=0, ik_reseeded=0, descent_mode=None, approach_mode=None,
                hand_clearance=None, descent_tries=[], retreat_mode=None)
    res = _plan(env, grasp, placement, seed, planner, place_z, hover_z, backoff, check_hand, info)
    res.extra = dict(res.extra or {})
    res.extra["fix"] = info
    if res.ok:
        res.extra["descent_mode"] = info["descent_mode"]
        res.extra["approach_mode"] = info["approach_mode"]
    return res


def _approach_candidates(T_grasp, backoff):
    """(name, T_approach, move) in order: the old choice first (``plan_pick_place_v``), then the others.
    ``move`` is "line" (Cartesian line) or "joint" (straight joint segment, as the old vertical approach)."""
    az = float(T_grasp[2, 2])
    vert = T_grasp.copy()
    vert[2, 3] += APPROACH_Z
    axis = pt._backoff_pose(T_grasp, backoff, clamp_down=False)
    axis[2, 3] = max(axis[2, 3], T_grasp[2, 3])
    cands = []
    if az > -0.5:
        cands += [("axis_line", axis, "line"), ("vertical", vert, "joint")]
    elif az > -0.97:
        tilted = T_grasp.copy()
        tilted[:3, 3] = T_grasp[:3, 3] - APPROACH_Z * T_grasp[:3, 2] / -az
        cands += [("tilted", tilted, "joint"), ("vertical_line", vert, "line"), ("axis_line", axis, "line")]
    else:
        cands += [("vertical", vert, "joint"), ("vertical_line", vert, "line")]
        if _angle_deg(axis[:3, 3] - T_grasp[:3, 3], UP) > DIR_DEDUP_DEG:
            cands.append(("axis_line", axis, "line"))
    return cands


def _with_tries(res: MotionResult, tries) -> MotionResult:
    if tries:
        res.reason = f"{res.reason} [descent: {' '.join(tries)}]"
    return res


def _plan(env, grasp, placement, seed, planner, place_z, hover_z, backoff, check_hand, info) -> MotionResult:
    if placement.object_id != grasp.object_id:
        return MotionResult(status="unreachable", phase="approach", reason="grasp and placement name different objects")
    oid = grasp.object_id
    state = env.get_state()
    t0 = time.perf_counter()
    hover_z = pt.hover_z_for(env, oid) if hover_z is None else hover_z
    lean = pt.is_lean(env, oid)
    try:
        T_grasp = grasp.tcp_in_world(env.T_world_obj(oid))
        T_lift = lift_pose(env, oid, T_grasp)
        T_place = grasp.tcp_in_world(placement.T_world_obj)
        T_down = T_place.copy()
        T_down[2, 3] += place_z
        L = hover_z - place_z                       # pre-place distance (the old hover height above the release)
        pinch = pp.pinch_opening(env, grasp)
        pre = pre_grasp_opening(grasp)
        T_oc = grasp.T_obj_tcp
        targets = {}

        # Goals in the old order: grasp, approach (every candidate), lift, release.
        q, ok, pe, re = ik_to_tcp(env, T_grasp, env.arm_q.copy(), gripper=pre, seed=seed, margin=0.0)
        if not ok:
            return MotionResult(status="ik_failed", phase="grasp", reason=f"grasp: IK pos {pe * 1000:.1f} mm, rot {re:.3f} rad")
        targets["grasp"] = q
        approaches, first_ik_fail = [], None
        for name, T_app, move in _approach_candidates(T_grasp, backoff):
            q, ok, pe, re = ik_goal(env, T_app, targets["grasp"], "approach", pre, seed=seed, margin=PLAN_MARGIN,
                                    strict=True, info=info)
            if ok:
                approaches.append((name, T_app, move, q))
            elif first_ik_fail is None:
                first_ik_fail = _ik_fail("approach", pe, re, info)
        if not approaches:
            return first_ik_fail
        q, ok, pe, re = ik_to_tcp(env, T_lift, targets["grasp"], gripper=pinch, held_object=oid, T_obj_tcp=T_oc,
                                  seed=seed, margin=0.0)
        if not ok:
            return MotionResult(status="ik_failed", phase="lift", reason=f"lift: IK pos {pe * 1000:.1f} mm, rot {re:.3f} rad")
        targets["lift"] = q
        q, ok, pe, re = ik_goal(env, T_down, targets["lift"], "release", pinch, oid, T_oc, seed=seed, margin=0.0,
                                info=info)
        if not ok:
            return _ik_fail("release", pe, re, info)
        targets["release"] = q

        # 1a. release hygiene at HAND_CLEAR_FIX.
        T_obj_rel = placement.T_world_obj.copy()
        T_obj_rel[2, 3] += place_z
        env.set_arm_q(targets["release"])
        env.set_gripper(pre)
        env.set_object_T(oid, T_obj_rel)
        clear = pt.hand_clearance(env, oid)
        env.set_state(state)
        info["hand_clearance"] = float(clear)
        if check_hand and clear < HAND_CLEAR_FIX:
            return MotionResult(status="collision", phase="release",
                                reason=f"release: hand body {clear * 1000:.1f} mm from the object (< {HAND_CLEAR_FIX * 1000:.0f})")

        # 3. approach + move into the grasp: first candidate whose move and RRT both work.
        strict_descent = "wall_normal" in env.assets[oid].meta
        pieces, first_fail = [], None
        q_now = env.arm_q.copy()
        for name, T_app, move, q_app in approaches:
            if move == "line":
                gm = line_f(env, q_app, T_app, T_grasp, pre, "grasp", strict=strict_descent, relax_end=False, info=info)
            else:
                gm = plan_segment(env, targets["grasp"], q_app, pre, "grasp", seed + 1, straight=True,
                                  step=FINE_STEP, strict=strict_descent)
            if not gm.ok:
                first_fail = first_fail or gm
                continue
            with env.collision_margin_ctx(PLAN_MARGIN):
                app = plan_segment(env, q_app, q_now, pre, "approach", seed, planner=planner, strict=True)
            if not app.ok:
                first_fail = first_fail or app
                continue
            info["approach_mode"] = name
            targets["approach"] = q_app
            if move == "line":
                targets["grasp"] = gm.extra["q_end"]
            break
        if info["approach_mode"] is None:
            return first_fail
        pieces.append((app.joint_traj, app.gripper_cmds))
        pieces.append(hold_gripper(targets["approach"], pre, pre, SETTLE_STEPS))
        pieces.append((gm.joint_traj, gm.gripper_cmds))
        pieces.append(hold_gripper(targets["grasp"], pre, pre, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["grasp"], pre, pinch, CLOSE_STEPS))

        lift = plan_segment(env, targets["lift"], targets["grasp"], pinch, "lift", seed + 2, held_object=oid,
                            T_obj_tcp=T_oc, ignore_finger_table=True)
        if not lift.ok:
            return lift
        pieces.append((lift.joint_traj, lift.gripper_cmds))
        held_check = len(join_paths(pieces)[0])

        # 2. descent: directions in order, then the tube RRT; transport goes to the winner's pre-place point.
        tries, fails, pre_qs = info["descent_tries"], [], []
        release = transport = None
        dirs = descent_dirs(env, oid, T_down, placement.T_world_obj)
        d_used = UP
        if straight_blocked(env, targets["release"], targets["release"], pinch, oid, T_oc):
            # The held object (or the hand) collides at the release pose itself: no descent can reach it.
            info["descent_tries"].append("goal:blocked")
            hits = blocking_contacts(env, targets["release"], pinch, oid, T_oc)
            return _with_tries(MotionResult(status="collision", phase="release",
                                            reason=f"release: goal configuration is in collision ({hits})"),
                               info["descent_tries"])
        for name, d in dirs:
            T_pre = T_down.copy()
            T_pre[:3, 3] += L * d
            q_pre, ok, pe, re = ik_goal(env, T_pre, targets["release"], "transport", pinch, oid, T_oc, seed=seed,
                                        margin=PLAN_MARGIN, info=info)
            if not ok:
                tries.append(f"{name}:ik")
                fails.append(_ik_fail("transport", pe, re, info))
                continue
            pre_qs.append((name, q_pre, d))
            mode = name
            rel = line_f(env, q_pre, T_pre, T_down, pinch, "release", held_object=oid, T_obj_tcp=T_oc, info=info)
            if not rel.ok and name == "vertical":
                # the old fallback: straight joint segment hover -> release
                rel = plan_segment(env, targets["release"], q_pre, pinch, "release", seed + 4, held_object=oid,
                                   T_obj_tcp=T_oc, straight=True, step=FINE_STEP)
                mode = "vertical_joint"
                if rel.ok:
                    rel.extra["q_end"] = targets["release"]
            if not rel.ok:
                tries.append(f"{name}:collides" if rel.status == "collision" else f"{name}:line_ik")
                fails.append(rel)
                continue
            with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
                tr = plan_segment(env, q_pre, targets["lift"], pinch, "transport", seed + 3, held_object=oid,
                                  T_obj_tcp=T_oc, planner=planner)
            if not tr.ok:
                tries.append(f"{name}:transport")
                fails.append(tr)
                continue
            release, transport, info["descent_mode"], d_used = rel, tr, mode, d
            targets["transport"] = q_pre
            break
        if release is None and pre_qs:
            name, q_pre, d = next((c for c in pre_qs if c[0] == "vertical"), pre_qs[0])
            rel = tube_rrt(env, q_pre, targets["release"], pinch, "release", seed + 6, held_object=oid, T_obj_tcp=T_oc)
            if rel.ok:
                with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
                    tr = plan_segment(env, q_pre, targets["lift"], pinch, "transport", seed + 3, held_object=oid,
                                      T_obj_tcp=T_oc, planner=planner)
                if tr.ok:
                    release, transport, info["descent_mode"], d_used = rel, tr, f"tube({name})", d
                    targets["transport"] = q_pre
                else:
                    tries.append(f"tube({name}):transport")
            else:
                tries.append(f"tube({name}):fail")
        if release is None:
            return _with_tries(fails[0], tries)
        targets["release"] = release.extra["q_end"]
        tr_traj, tr_grips = transport.joint_traj, transport.gripper_cmds
        if env.assets[oid].kind == "ndf_mug":
            tr_traj = densify_path(tr_traj, 0.025)
            tr_grips = np.full(len(tr_traj), pinch, dtype=np.float64)
        pieces.append((tr_traj, tr_grips))
        pieces.append((release.joint_traj, release.gripper_cmds))
        pieces.append(hold_gripper(targets["release"], pinch, pinch, SETTLE_STEPS))
        open_steps = pt.OPEN_STEPS_LEAN if lean else OPEN_STEPS
        pieces.append(hold_gripper(targets["release"], pinch, pre, open_steps))
        pieces.append(hold_gripper(targets["release"], pre, pre, SETTLE_STEPS))

        env.set_object_T(oid, placement.T_world_obj)
        extra_dirs = _dedup([("descent", d_used)] + tine_dirs(env, oid, placement.T_world_obj))
        retreat = _plan_retreat_f(env, targets, T_down, pre, seed + 5, planner, backoff, extra_dirs, info)
        if not retreat.ok:
            return retreat
        pieces.extend(retreat.extra["pieces"])
        targets["retreat"] = retreat.extra["q_end"]
        info["retreat_mode"] = retreat.extra["mode"]

        traj, grips = join_paths(pieces)
        return MotionResult(status="success", joint_traj=traj, gripper_cmds=grips, phase="retreat",
                            extra={"plan_s": time.perf_counter() - t0, "samples": int(len(traj)), "targets": targets,
                                   "held_check": held_check, "hand_clearance": clear, "pinch": pinch,
                                   "retreat_mode": retreat.extra["mode"]})
    finally:
        env.set_state(state)


def _plan_retreat_f(env, targets, T_down, pre, seed, planner, backoff, extra_dirs, info) -> MotionResult:
    """``planner_tweaks._plan_retreat`` with relaxed line IK and, after its four back-off candidates, the
    descent direction and the tine directions (full back-off length)."""
    d = -T_down[:3, 2].copy()
    d[2] = max(0.0, d[2])
    d /= max(np.linalg.norm(d), 1e-9)
    diag = (d + UP) / max(np.linalg.norm(d + UP), 1e-9)
    cands = [("axis", d, backoff), ("axis_half", d, backoff / 2), ("diag", diag, backoff), ("up", UP, backoff)]
    names = {"axis", "axis_half", "diag", "up"}
    for name, e in extra_dirs:
        if all(_angle_deg(e, c) > DIR_DEDUP_DEG for _, c, _ in cands):
            cands.append((name, e, backoff))
    back, T_back, bname = None, None, None
    for name, direction, length in cands:
        T_b = T_down.copy()
        T_b[:3, 3] += length * direction
        cand = line_f(env, targets["release"], T_down, T_b, pre, "retreat", info=info)
        if cand.ok:
            back, T_back, bname = cand, T_b, name
            break
        back = back or cand
    if not back.ok:
        return back
    pieces = [(back.joint_traj, back.gripper_cmds)]
    q_back = back.extra["q_end"]
    q_goal = targets["transport"]
    with env.collision_margin_ctx(PLAN_MARGIN):
        rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=True)
    mode = "backoff+rrt" if bname in names else f"backoff({bname})+rrt"
    if not rrt.ok:
        T_up = T_back.copy()
        T_up[2, 3] += 0.05
        up = line_f(env, q_back, T_back, T_up, pre, "retreat", info=info)
        if up.ok:
            pieces.append((up.joint_traj, up.gripper_cmds))
            q_back = up.extra["q_end"]
            with env.collision_margin_ctx(PLAN_MARGIN):
                rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=True)
            mode = mode.replace("+rrt", "+up+rrt")
        if not rrt.ok:
            rrt = plan_segment(env, q_goal, q_back, pre, "retreat", seed, planner=planner, strict=False)
            mode += "(no margin)"
    if not rrt.ok:
        return rrt
    pieces.append((rrt.joint_traj, rrt.gripper_cmds))
    return MotionResult(status="success", phase="retreat", extra={"pieces": pieces, "q_end": q_goal, "mode": mode})


# ----------------------------------------------------------------------------- call log (both switch states)
def _log_path() -> Optional[str]:
    return os.environ.get("DISH_PLANNER_FIX_LOG") or None


def log_event(rec: dict):
    path = _log_path()
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def log_call(env, grasp, seed, res: MotionResult, fix: bool):
    """One JSON line per ``plan_pick_place_v`` call when ``DISH_PLANNER_FIX_LOG`` is set; reads only."""
    if not _log_path():
        return
    ex = res.extra or {}
    fx = ex.get("fix") or {}
    log_event(dict(event="pick_place", fix=bool(fix), object=grasp.object_id, grasp=grasp.name, seed=int(seed),
                   status=res.status, phase=res.phase, reason=res.reason,
                   descent_mode=fx.get("descent_mode"), approach_mode=fx.get("approach_mode"),
                   relaxed_goals=fx.get("relaxed_goals", []), line_relaxed=fx.get("line_relaxed", 0),
                   ik_reseeded=fx.get("ik_reseeded", 0), descent_tries=fx.get("descent_tries", []),
                   hand_clearance=fx.get("hand_clearance", ex.get("hand_clearance")),
                   retreat_mode=ex.get("retreat_mode"), plan_s=ex.get("plan_s")))


# ----------------------------------------------------------------------------- A/B summary
def summarize(prefix: str, write_merged: bool = True) -> list:
    """Per-seed rows for ``<prefix>_s<k>-<k>.json`` (+ ``.plannerlog.jsonl``) written by scripts/planner_fix.sbatch:
    success, placed, in band (``policy.rescore_rows``), last blame, descent modes and relaxed-goal counts of the
    final ``plan_task`` (and over all calls). Writes the merged ``<prefix>_s<a>-<b>.json`` for
    ``python -m dish_arrange.arrangement.policy``."""
    import glob
    import re
    from . import policy
    files = []
    for f in glob.glob(f"{prefix}_s*-*.json"):
        m = re.fullmatch(re.escape(prefix) + r"_s(\d+)-(\d+)\.json", f)
        if m and m.group(1) == m.group(2):
            files.append((int(m.group(1)), f))
    files.sort()
    rows, out = [], []
    for seed, f in files:
        with open(f) as fh:
            rr = json.load(fh)
        rows += rr
        calls, last, blocks = [], [], 0
        lp = f[:-5] + ".plannerlog.jsonl"
        if os.path.exists(lp):
            with open(lp) as fh:
                for line in fh:
                    ev = json.loads(line)
                    if ev["event"] == "plan_task_begin":
                        last, blocks = [], blocks + 1
                    elif ev["event"] == "pick_place":
                        calls.append(ev)
                        last.append(ev)
        for r in rr:
            sc = policy.rescore_rows([r])["seeds"][0]
            b = r.get("blame") or {}
            ok_calls = [c for c in last if c["status"] == "success"]
            out.append(dict(
                seed=r["seed"], success=r["success"], success_band=sc["success_band"], placed=r["placed"], n=r["n"],
                ok_band=sc["ok_band"], complete=r["complete"],
                blame=(f"{b.get('object_id')} {b.get('reason')}" if b else "-"),
                descent=[f"{c['object']}:{c['descent_mode']}" for c in ok_calls],
                approach=[f"{c['object']}:{c['approach_mode']}" for c in ok_calls],
                relaxed_final=sum(len(c["relaxed_goals"]) for c in ok_calls),
                relaxed_all=sum(len(c["relaxed_goals"]) for c in calls),
                line_relaxed_all=sum(c.get("line_relaxed", 0) for c in calls),
                non_vertical_all=sum(1 for c in calls if c["status"] == "success"
                                     and c["descent_mode"] not in (None, "vertical")),
                hand_clear_final=[round(1000 * c["hand_clearance"], 1) for c in ok_calls
                                  if c.get("hand_clearance") is not None],
                calls=len(calls), plan_tasks=blocks, t_plan=r.get("t_plan")))
    if write_merged and files:
        path = f"{prefix}_s{files[0][0]}-{files[-1][0]}.json"
        with open(path, "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
    return out


if __name__ == "__main__":        # python -m dish_arrange.arrangement.planner_fixes out/full_loop/<name>_pfix1 [...]
    import sys
    for prefix in sys.argv[1:]:
        rows = summarize(prefix)
        print(f"## {prefix}")
        print("| seed | success (band) | placed | in band | descent (final plan) | relaxed goals final/all | last blame |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['seed']} | {r['success']} ({r['success_band']}) | {r['placed']}/{r['n']} | {r['ok_band']}/{r['n']} "
                  f"| {', '.join(r['descent']) or '-'} | {r['relaxed_final']}/{r['relaxed_all']} | {r['blame'][:110]} |")
        if rows:
            print(f"total: success {sum(r['success'] for r in rows)}/{len(rows)}, placed {sum(r['placed'] for r in rows)}/"
                  f"{sum(r['n'] for r in rows)}, in band {sum(r['ok_band'] for r in rows)}/{sum(r['n'] for r in rows)}")
