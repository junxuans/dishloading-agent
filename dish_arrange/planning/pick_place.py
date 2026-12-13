"""Full pick-and-place for one grasp and one placement.

Short vertical motions (descend, lift off the table, lower into the slot, retreat)
are straight lines in joint space. Approach and transport use RRT-Connect via
``plan_to_config``. Planning only teleports; the returned trajectory is what
``env.follow_trajectory`` executes. The caller's sim state is restored.
"""
from __future__ import annotations

import time

import numpy as np

from ..contracts import GRIPPER_OPEN, MotionResult, mat_to_quat
from ..ik import solve_ik
from .rrt import DIST_TOL, densify_path, plan_to_config

APPROACH_Z = 0.10
LIFT_Z = 0.15
HOVER_Z = 0.12
PLACE_Z = 0.01
CLOSE_STEPS = 60
OPEN_STEPS = 40
SETTLE_STEPS = 25   # hold the arm at the grasp/release pose before moving the fingers (servo lag)
JOINT_STEP = 0.05
FINE_STEP = JOINT_STEP / 4   # slower resampling for the final descent onto the object and into the slot
PLAN_MARGIN = 0.015          # clearance required of free-space (RRT) segments
LIMIT_MARGIN = 0.15          # rad; IK solutions closer than this to a joint limit are retried
SUPPORT_SLACK = 0.002        # lift: allowed extra penetration into what the object was resting on


def ik_to_tcp(env, T_world_tcp, q0, gripper=None, held_object=None, T_obj_tcp=None, seed=0, retries=10,
              margin=0.0):
    """Joint angles that put the TCP on ``T_world_tcp``. Does not move ``env``.

    With ``gripper`` given, the solution is also checked for forbidden contacts (arm
    teleported, carried object welded by ``T_obj_tcp``); if it collides, IK is retried
    from a few deterministic random postures and the first collision-free solution is
    returned. A horizontal grasp near the table has several IK branches and only some
    keep the wrist links above the table or clear of a neighbour. ``margin`` is the
    clearance required (see ``env.collision_margin_ctx``), for free-space targets.
    """
    pos = T_world_tcp[:3, 3]
    quat = mat_to_quat(T_world_tcp[:3, :3])
    first = solve_ik(env.model, env.data, pos, target_quat=quat, q0=q0)
    if gripper is None:
        return first
    state = env.get_state()
    rng = np.random.default_rng(seed)
    lo, hi = env.model.jnt_range[:7].T
    if not first[1]:
        # The chained start posture can sit in the wrong IK branch; retry from the home
        # posture and a few random ones before giving up on the pose.
        from ..contracts import HOME_Q
        for q_seed in [HOME_Q] + [rng.uniform(lo, hi) * 0.5 + HOME_Q * 0.5 for _ in range(retries)]:
            cand = solve_ik(env.model, env.data, pos, target_quat=quat, q0=q_seed, n_restarts=2)
            if cand[1]:
                first = cand
                break
        else:
            return first
    try:
        def collides(q):
            # Treat a solution hugging a joint limit like a collision: the vertical move that
            # follows (descend / lift) would have to leave the branch.
            if np.any(q - lo < LIMIT_MARGIN) or np.any(hi - q < LIMIT_MARGIN):
                return True
            env.set_arm_q(q)
            env.set_gripper(gripper)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            tol = env.contact_threshold()
            return any(c["dist"] <= tol for c in env.forbidden_contacts(held_object))

        with env.collision_margin_ctx(margin, extra_bodies=[held_object] if held_object else ()):
            if not collides(first[0]):
                return first
            for _ in range(retries):
                q_seed = rng.uniform(lo, hi) * 0.5 + np.asarray(q0, dtype=np.float64) * 0.5
                cand = solve_ik(env.model, env.data, pos, target_quat=quat, q0=q_seed, n_restarts=2)
                if cand[1] and not collides(cand[0]):
                    return cand
        return first
    finally:
        env.set_state(state)


def pinch_opening(env, grasp) -> float:
    """Per-finger opening that meets the object.

    A rim pinch closes on the wall. A side grasp closes on the body diameter.
    Commanding fully shut drives the pads through the dish and shoves it.
    """
    asset = env.assets[grasp.object_id]
    info = asset.meta.get("decomposer_info", {})
    wall = float(asset.meta.get("wall", info.get("wall_thickness", 0.004)))
    radius = float(asset.meta.get("radius", info.get("rim_outer_radius", asset.extents[0] / 2)))
    if grasp.name.startswith("side"):
        # Total jaw is twice this, so the pads meet the body with a light squeeze.
        opening = radius - 0.001
    else:
        # Half the wall, minus a fraction of a millimetre. More than that drives the
        # pads through a thin box wall and the dish slips out. A slanted wall measured
        # across its face (pads parallel to it) is thinner than measured horizontally.
        if "wall_normal" in asset.meta:
            # Utensil rim pinch. Wide bowls and plates hang off the pinch with a large moment
            # and swing out with a light squeeze, so they get 1.2 mm past contact. Cups and mugs
            # keep 0.4 mm: deeper, the pads embed in a thin narrow wall and one of them stays
            # stuck to it when the gripper opens (the opening force then shoves the hand away).
            squeeze = 0.0012 if asset.meta.get("category") in ("bowl", "plate") else 0.0004
            opening = float(asset.meta["wall_normal"]) / 2.0 - squeeze
        else:
            opening = wall / 2.0 - 0.0004
    return float(np.clip(opening, 0.001, GRIPPER_OPEN))


def pre_grasp_opening(grasp) -> float:
    """Per-finger opening before closing and after release: ``Grasp.width`` (contract), at most fully open.

    A rim pinch on a narrow cup must not open fully: with the TCP on the wall, the inner
    finger of an 8 cm jaw lands on the far rim of a 5 cm cup during the descent, and
    opening fully at release pushes the cup over from the inside.
    """
    width = float(grasp.width) if grasp.width else GRIPPER_OPEN
    return float(np.clip(width, 0.005, GRIPPER_OPEN))


def hold_gripper(q, grip_from, grip_to, steps):
    """Stay at ``q`` while the gripper command moves from ``grip_from`` to ``grip_to``."""
    traj = np.repeat(np.asarray(q, dtype=np.float64)[None], steps, axis=0)
    grips = np.linspace(grip_from, grip_to, steps)
    return traj, grips


def join_paths(pieces):
    """Concatenate (traj, gripper) pieces, dropping a duplicated junction sample."""
    trajs, grips = [], []
    for traj, grip in pieces:
        traj = np.asarray(traj, dtype=np.float64)
        grip = np.asarray(grip, dtype=np.float64)
        if trajs and len(traj) and np.allclose(trajs[-1][-1], traj[0]) and abs(grips[-1][-1] - grip[0]) < 1e-9:
            traj, grip = traj[1:], grip[1:]
        if len(traj) == 0:
            continue
        trajs.append(traj)
        grips.append(grip)
    return np.vstack(trajs), np.concatenate(grips)


def failed(phase, result):
    result.phase = phase
    if result.reason:
        result.reason = f"{phase}: {result.reason}"
    return result


def finger_table(contact):
    return contact["kind"] == ("finger", "table")


def straight_blocked(env, q_a, q_b, gripper, held_object=None, T_obj_tcp=None, ignore_finger_table=False,
                     strict=False):
    """True if the joint segment collides. Restores ``env``.

    ``ignore_finger_table`` is only for the lift off the table: a rim pinch that
    has just closed still touches the tabletop, which ``forbidden_contacts`` flags,
    and the next motion is what clears it. For the same reason the held object may
    keep touching whatever it was resting on at the start (a cup leaning inside a bowl
    slides up along the bowl's wall) as long as it does not dig in more than
    ``SUPPORT_SLACK`` beyond the resting contact's own (soft-contact) penetration. ``strict`` also forbids finger-object contacts.
    """
    state = env.get_state()
    tol = env.contact_threshold() if hasattr(env, "contact_threshold") else DIST_TOL
    resting_on = {}          # body the held object rests on -> deepest penetration at the start
    if ignore_finger_table and held_object is not None:
        for c in env.get_contacts():
            b = (c["body1"], c["body2"])
            if held_object in b and c["dist"] <= tol:
                other = b[1] if b[0] == held_object else b[0]
                if "finger" not in other:
                    resting_on[other] = min(resting_on.get(other, 0.0), float(c["dist"]))
    try:
        path = densify_path([np.asarray(q_a, dtype=np.float64), np.asarray(q_b, dtype=np.float64)], FINE_STEP)
        for q in path:
            env.set_arm_q(q)
            env.set_gripper(gripper)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            for contact in env.forbidden_contacts(held_object, strict=strict):
                if contact["dist"] > tol:
                    continue
                if ignore_finger_table and finger_table(contact):
                    continue
                pair = (contact["body1"], contact["body2"])
                other = pair[1] if pair[0] == held_object else pair[0]
                if held_object in pair and other in resting_on \
                        and contact["dist"] > resting_on[other] - SUPPORT_SLACK:
                    continue
                return True
        return False
    finally:
        env.set_state(state)


def plan_segment(env, q_goal, q_start, gripper, phase, seed, held_object=None, T_obj_tcp=None,
                 ignore_finger_table=False, planner="rrt", straight=False, strict=False, step=JOINT_STEP):
    """A checked straight line, or a joint-space search.

    ``straight`` (or ``ignore_finger_table``) checks the joint-space line and returns it
    resampled at ``step``; this is for the short vertical moves (descend onto the object,
    lift, lower into the slot, retreat) where a search could wander. ``strict`` forbids
    finger-object contacts, for motions that are not the grasp itself.

    ``rrt`` and ``ompl`` search this scene directly. ``edmp`` is the published
    diffusion prior, guided by boxes from the current geoms. ``diffusion`` is the
    local U-Net, which does not see obstacles.
    """
    if ignore_finger_table or straight:
        if straight_blocked(env, q_start, q_goal, gripper, held_object, T_obj_tcp,
                            ignore_finger_table=ignore_finger_table, strict=strict):
            return MotionResult(status="collision", reason=f"{phase}: straight joint segment collides", phase=phase)
        path = densify_path([np.asarray(q_start, dtype=np.float64), np.asarray(q_goal, dtype=np.float64)], step)
        return MotionResult(status="success", joint_traj=path, gripper_cmds=np.full(len(path), gripper), phase=phase)
    if planner == "ompl":
        from .ompl_planner import plan_with_ompl
        result = plan_with_ompl(
            env, q_goal, q_start, held_object=held_object, T_obj_tcp=T_obj_tcp,
            gripper=gripper, seed=seed,
        )
    elif planner == "edmp":
        from .edmp_planner import plan_with_edmp
        result = plan_with_edmp(
            env, q_goal, q_start, held_object=held_object, T_obj_tcp=T_obj_tcp,
            gripper=gripper, seed=seed,
        )
    elif planner == "diffusion":
        from .diffusion_planner import plan_with_diffusion
        result = plan_with_diffusion(
            env, q_goal, q_start, held_object=held_object, T_obj_tcp=T_obj_tcp,
            gripper=gripper, seed=seed,
        )
    else:
        result = plan_to_config(
            env, q_goal, q_start, held_object=held_object, T_obj_tcp=T_obj_tcp,
            gripper=gripper, seed=seed, strict=strict,
        )
    if not result.ok:
        return failed(phase, result)
    result.phase = phase
    return result


SIDE_RISE = 0.02


def approach_pose(T_grasp):
    """Pre-grasp TCP pose. A top grasp comes straight down. A tilted top grasp (pads along a flared
    wall) backs off along its own approach axis, rising ``APPROACH_Z``, so the outer finger does not
    sweep through the wall on the way down. A side grasp (approach within ~17 deg of horizontal or
    pointing up, e.g. the rim of a cup lying on its side) backs off ``APPROACH_Z`` along its axis
    and rises ``SIDE_RISE`` to stay clear of the table."""
    T_approach = T_grasp.copy()
    zz = T_grasp[2, 2]
    if zz <= -0.97:
        T_approach[2, 3] += APPROACH_Z
    elif zz < -0.5:
        T_approach[:3, 3] = T_grasp[:3, 3] - APPROACH_Z * T_grasp[:3, 2] / -zz
    elif zz < -0.3:
        T_approach[2, 3] += APPROACH_Z
    else:
        T_approach[:3, 3] = T_grasp[:3, 3] - APPROACH_Z * T_grasp[:3, 2] + [0, 0, SIDE_RISE]
    return T_approach


def lift_pose(env, oid, T_grasp, tilt_min_deg: float = 8.0):
    """TCP pose after the lift: straight up, or for a tilted object (leaning in a bowl, on a rim)
    out along the object's own axis, rising ``LIFT_Z``, so it slides out of what holds it."""
    T_lift = T_grasp.copy()
    axis = env.T_world_obj(oid)[:3, 2]
    if axis[2] > 0.3 and np.degrees(np.arccos(np.clip(axis[2], -1, 1))) > tilt_min_deg:
        T_lift[:3, 3] += LIFT_Z * axis / axis[2]
    else:
        T_lift[2, 3] += LIFT_Z
    return T_lift


def plan_pick_place(env, grasp, placement, seed: int = 0, planner: str = "rrt",
                    place_z: float = PLACE_Z) -> MotionResult:
    """Plan approach, grasp, lift, transport, release, and retreat for one object."""
    if placement.object_id != grasp.object_id:
        return MotionResult(status="unreachable", phase="approach",
                            reason="grasp and placement name different objects")
    oid = grasp.object_id
    state = env.get_state()
    t0 = time.perf_counter()
    try:
        T_grasp = grasp.tcp_in_world(env.T_world_obj(oid))
        T_approach = approach_pose(T_grasp)
        T_lift = lift_pose(env, oid, T_grasp)
        T_place = grasp.tcp_in_world(placement.T_world_obj)
        T_hover = T_place.copy()
        T_hover[2, 3] += HOVER_Z
        T_down = T_place.copy()
        T_down[2, 3] += place_z

        # Solve the constrained poses first and seed the pose vertically above each from it,
        # so approach/grasp, grasp/lift and hover/release share one IK branch and the straight
        # joint-space moves between them stay short. (Solving hover first can land on a branch
        # at a joint limit from which the descent has to jump branches and collide.)
        pinch = pinch_opening(env, grasp)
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
                seed=seed, margin=PLAN_MARGIN if name in ("approach", "transport") else 0.0,
            )
            if not ok:
                return MotionResult(
                    status="ik_failed", phase=name,
                    reason=f"{name}: IK pos {pos_err * 1000:.1f} mm, rot {rot_err:.3f} rad",
                )
            targets[name] = q
        pieces = []
        # Free-space searches (approach, transport) keep PLAN_MARGIN clearance from everything
        # and may not brush any object with the fingers; the executed path lags the plan by
        # a couple of cm at speed, and an RRT path otherwise skims obstacles.
        with env.collision_margin_ctx(PLAN_MARGIN):
            approach = plan_segment(env, targets["approach"], env.arm_q, pre, "approach", seed,
                                    planner=planner, strict=True)
        if not approach.ok:
            return approach
        pieces.append((approach.joint_traj, approach.gripper_cmds))
        # Converge above the object before the descent, then descend slowly along a straight
        # joint-space line: the finger clearance of a side grasp is 5 mm per side.
        pieces.append(hold_gripper(targets["approach"], pre, pre, SETTLE_STEPS))

        # Utensil rim pinches (sized pre-grasp opening): no finger may touch the object on the
        # way down, only the close may; a descent that would is a planning failure, so the
        # coordinator moves to another grasp. The scripted mug/cup grasps open fully and brush
        # the rim by design, so they keep the old check.
        strict_descent = "wall_normal" in env.assets[oid].meta
        grasp_move = plan_segment(env, targets["grasp"], targets["approach"], pre, "grasp", seed + 1,
                                  straight=True, step=FINE_STEP, strict=strict_descent)
        if not grasp_move.ok:
            return grasp_move
        pieces.append((grasp_move.joint_traj, grasp_move.gripper_cmds))
        # Let the servos converge on the grasp pose before closing: a side grasp that closes
        # while the arm still lags a few cm above its target pinches the rim and stalls.
        pieces.append(hold_gripper(targets["grasp"], pre, pre, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["grasp"], pre, pinch, CLOSE_STEPS))

        # The closed fingers still brush the table. Clear that with a straight lift,
        # then plan the rest of the lift like any other carried-object move.
        lift = plan_segment(
            env, targets["lift"], targets["grasp"], pinch, "lift", seed + 2,
            held_object=oid, T_obj_tcp=grasp.T_obj_tcp, ignore_finger_table=True,
        )
        if not lift.ok:
            return lift
        pieces.append((lift.joint_traj, lift.gripper_cmds))
        # Waypoint where the fingers have closed and the hand has lifted. Execution
        # checks that the object came with them before spending the rest of the path.
        held_check = len(join_paths(pieces)[0])

        with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
            transport = plan_segment(
                env, targets["transport"], targets["lift"], pinch, "transport", seed + 3,
                held_object=oid, T_obj_tcp=grasp.T_obj_tcp, planner=planner,
            )
        if not transport.ok:
            return transport
        pieces.append((transport.joint_traj, transport.gripper_cmds))

        release = plan_segment(
            env, targets["release"], targets["transport"], pinch, "release", seed + 4,
            held_object=oid, T_obj_tcp=grasp.T_obj_tcp, straight=True, step=FINE_STEP,
        )
        if not release.ok:
            return release
        pieces.append((release.joint_traj, release.gripper_cmds))
        pieces.append(hold_gripper(targets["release"], pinch, pinch, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["release"], pinch, pre, OPEN_STEPS))
        pieces.append(hold_gripper(targets["release"], pre, pre, SETTLE_STEPS))

        # A vertical retreat can hook a handle grasp. Back out along the
        # gripper's approach axis, without descending toward the rack.
        env.set_object_T(oid, placement.T_world_obj)
        targets["retreat"] = targets["transport"]
        if grasp.name.startswith("lndf_"):
            direction = -T_down[:3, 2].copy()
            direction[2] = max(0.0, direction[2])
            length = float(np.linalg.norm(direction))
            if length > 1e-9:
                T_retreat = T_down.copy()
                T_retreat[:3, 3] += HOVER_Z * direction / length
                q, ok, pe, re = ik_to_tcp(env, T_retreat, targets["release"], gripper=pre, seed=seed)
                if not ok:
                    return MotionResult(status="ik_failed", phase="retreat",
                                        reason=f"retreat: IK pos {pe * 1000:.1f} mm, rot {re:.3f} rad")
                targets["retreat"] = q
        retreat = plan_segment(env, targets["retreat"], targets["release"], pre, "retreat", seed + 5,
                               straight=True)
        if not retreat.ok:
            return retreat
        pieces.append((retreat.joint_traj, retreat.gripper_cmds))

        traj, grips = join_paths(pieces)
        return MotionResult(
            status="success",
            joint_traj=traj,
            gripper_cmds=grips,
            phase="retreat",
            extra={"plan_s": time.perf_counter() - t0, "samples": int(len(traj)),
                   "targets": targets, "held_check": held_check},
        )
    finally:
        env.set_state(state)


def plan_place(env, grasp, placement, seed: int = 0, planner: str = "rrt", opening=None,
               place_z: float = PLACE_Z) -> MotionResult:
    """Transport, release and retreat for an object that is already in the hand.

    ``grasp.T_obj_tcp`` is the *measured* in-hand pose (after a lift the object can sit a
    few millimetres or degrees away from the planned grasp). Starts at the current arm
    configuration. ``opening`` is the current per-finger command (defaults to the pinch).
    The caller's sim state is restored.
    """
    oid = grasp.object_id
    state = env.get_state()
    t0 = time.perf_counter()
    try:
        pinch = pinch_opening(env, grasp) if opening is None else float(opening)
        pre = pre_grasp_opening(grasp)
        q_now = env.arm_q.copy()
        T_place = grasp.tcp_in_world(placement.T_world_obj)
        T_down = T_place.copy()
        T_down[2, 3] += place_z
        T_hover = T_place.copy()
        T_hover[2, 3] += HOVER_Z
        targets = {}
        # Release first, then the hover seeded from it, so the descent stays on one IK branch.
        for name, T, margin in (("release", T_down, 0.0), ("transport", T_hover, PLAN_MARGIN)):
            q_seed = q_now if name == "release" else targets["release"]
            q, ok, pos_err, rot_err = ik_to_tcp(
                env, T, q_seed, gripper=pinch,
                held_object=oid, T_obj_tcp=grasp.T_obj_tcp, seed=seed, margin=margin)
            if not ok:
                return MotionResult(status="ik_failed", phase=name,
                                    reason=f"{name}: IK pos {pos_err * 1000:.1f} mm, rot {rot_err:.3f} rad")
            targets[name] = q
        pieces = []
        with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
            transport = plan_segment(env, targets["transport"], q_now, pinch, "transport", seed,
                                     held_object=oid, T_obj_tcp=grasp.T_obj_tcp, planner=planner)
        if not transport.ok:
            return transport
        pieces.append((transport.joint_traj, transport.gripper_cmds))
        release = plan_segment(env, targets["release"], targets["transport"], pinch, "release", seed + 1,
                               held_object=oid, T_obj_tcp=grasp.T_obj_tcp, straight=True, step=FINE_STEP)
        if not release.ok:
            return release
        pieces.append((release.joint_traj, release.gripper_cmds))
        pieces.append(hold_gripper(targets["release"], pinch, pinch, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["release"], pinch, pre, OPEN_STEPS))
        pieces.append(hold_gripper(targets["release"], pre, pre, SETTLE_STEPS))
        env.set_object_T(oid, placement.T_world_obj)
        retreat = plan_segment(env, targets["transport"], targets["release"], pre, "retreat", seed + 2,
                               straight=True)
        if not retreat.ok:
            return retreat
        pieces.append((retreat.joint_traj, retreat.gripper_cmds))
        traj, grips = join_paths(pieces)
        return MotionResult(status="success", joint_traj=traj, gripper_cmds=grips, phase="retreat",
                            extra={"plan_s": time.perf_counter() - t0, "targets": targets})
    finally:
        env.set_state(state)


def plan_pick(env, grasp, q_carry, seed: int = 0, planner: str = "rrt") -> MotionResult:
    """Approach, grasp, lift, then carry the object to the arm configuration ``q_carry``.

    The object is not placed in this plan (the grasp stress test only checks the pick; a caller that
    moves the object elsewhere places it later with ``plan_place``). ``extra["held_check"]``
    is the waypoint after the lift where execution checks the object came along.
    """
    oid = grasp.object_id
    state = env.get_state()
    t0 = time.perf_counter()
    try:
        T_grasp = grasp.tcp_in_world(env.T_world_obj(oid))
        T_approach = approach_pose(T_grasp)
        T_lift = lift_pose(env, oid, T_grasp)
        pinch = pinch_opening(env, grasp)
        pre = pre_grasp_opening(grasp)
        targets = {}
        for name, T, seed_from in (("grasp", T_grasp, "current"), ("approach", T_approach, "grasp"),
                                   ("lift", T_lift, "grasp")):
            carrying = name == "lift"
            q_seed = env.arm_q.copy() if seed_from == "current" else targets[seed_from]
            q, ok, pos_err, rot_err = ik_to_tcp(
                env, T, q_seed, gripper=pinch if carrying else pre,
                held_object=oid if carrying else None, T_obj_tcp=grasp.T_obj_tcp if carrying else None,
                seed=seed, margin=PLAN_MARGIN if name == "approach" else 0.0)
            if not ok:
                return MotionResult(status="ik_failed", phase=name,
                                    reason=f"{name}: IK pos {pos_err * 1000:.1f} mm, rot {rot_err:.3f} rad")
            targets[name] = q
        targets["carry"] = np.asarray(q_carry, dtype=np.float64)
        pieces = []
        with env.collision_margin_ctx(PLAN_MARGIN):
            approach = plan_segment(env, targets["approach"], env.arm_q, pre, "approach", seed,
                                    planner=planner, strict=True)
        if not approach.ok:
            return approach
        pieces.append((approach.joint_traj, approach.gripper_cmds))
        pieces.append(hold_gripper(targets["approach"], pre, pre, SETTLE_STEPS))
        strict_descent = "wall_normal" in env.assets[oid].meta
        grasp_move = plan_segment(env, targets["grasp"], targets["approach"], pre, "grasp", seed + 1,
                                  straight=True, step=FINE_STEP, strict=strict_descent)
        if not grasp_move.ok:
            return grasp_move
        pieces.append((grasp_move.joint_traj, grasp_move.gripper_cmds))
        pieces.append(hold_gripper(targets["grasp"], pre, pre, SETTLE_STEPS))
        pieces.append(hold_gripper(targets["grasp"], pre, pinch, CLOSE_STEPS))
        lift = plan_segment(env, targets["lift"], targets["grasp"], pinch, "lift", seed + 2,
                            held_object=oid, T_obj_tcp=grasp.T_obj_tcp, ignore_finger_table=True)
        if not lift.ok:
            return lift
        pieces.append((lift.joint_traj, lift.gripper_cmds))
        held_check = len(join_paths(pieces)[0])
        with env.collision_margin_ctx(PLAN_MARGIN, extra_bodies=[oid]):
            carry = plan_segment(env, targets["carry"], targets["lift"], pinch, "transport", seed + 3,
                                 held_object=oid, T_obj_tcp=grasp.T_obj_tcp, planner=planner)
        if not carry.ok:
            return carry
        pieces.append((carry.joint_traj, carry.gripper_cmds))
        traj, grips = join_paths(pieces)
        return MotionResult(status="success", joint_traj=traj, gripper_cmds=grips, phase="transport",
                            extra={"plan_s": time.perf_counter() - t0, "samples": int(len(traj)),
                                   "targets": targets, "held_check": held_check, "pinch": pinch})
    finally:
        env.set_state(state)
