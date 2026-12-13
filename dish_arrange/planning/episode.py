"""Week 3 coordinator.

Tries grasp and placement options under a budget. With more than two objects, each
dish in turn is tried first. After the lift, a grasp that did not pick the object
up is dropped and the next grasp is tried. A dish that still will not go waits
while the others are seated, then is tried again on a free slot. A failure is
tagged ``grasping``, ``planning``, or ``placement``.

``propose_grasps`` and ``propose_arrangements`` are the grasp and arrangement
modules. If either is still a stub, the stand-in is the rim-pinch family and the
rack slots. When a face-down goal has no free side grasp, the cup is turned on
the table with a rim pinch before the place. Greedy assigns the nearest free
slot; joint ranks slot assignments by the arrangement energy. That energy is
still travel distance until the learned placement energy exists.
"""
from __future__ import annotations

import time
from itertools import permutations

import numpy as np

from ..contracts import GRIPPER_OPEN, Arrangement, Grasp, Placement, euler_xyz_to_quat, pose_to_mat
from .pick_place import plan_pick_place
from .rrt import DIST_TOL


def rim_grasp(env, object_id, depth=0.025, yaw=0.0, name="top_rim"):
    """Scripted top-down rim pinch, the same construction as ``scripts/smoke_test.py``.

    ``yaw`` rotates the pinch around the cup axis, away from the side opposite the handle.
    """
    asset = env.assets[object_id]
    info = asset.meta.get("decomposer_info", {})
    if "radius" in asset.meta:
        radius, wall, rim_z = asset.meta["radius"], asset.meta.get("wall", 0.004), asset.height
        handle_deg = 90.0 if asset.meta.get("handle", False) else 0.0
        depth = min(depth, max(rim_z - 0.01, 0.006))
    else:
        radius = info.get("rim_outer_radius", asset.extents[0] / 2)
        wall = info.get("wall_thickness", 0.004)
        rim_z = info.get("rim_z", asset.height)
        handle_deg = info.get("handle_dir_deg") or 90.0
    ang = np.radians(handle_deg + 180.0) + yaw
    radius_mid = radius - wall / 2
    point = np.array([radius_mid * np.cos(ang), radius_mid * np.sin(ang), rim_z - depth])
    y_axis = np.array([np.cos(ang), np.sin(ang), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.cross(y_axis, z_axis)
    transform = np.eye(4)
    transform[:3, :3] = np.stack([x_axis, y_axis, z_axis], 1)
    transform[:3, 3] = point
    return Grasp(object_id=object_id, T_obj_tcp=transform, width=GRIPPER_OPEN,
                 approach_dir_obj=np.array([0.0, 0.0, -1.0]), name=name)


def fixed_grasps(env, object_id, n=3):
    """Rim-pinch family used until ``propose_grasps`` exists. Best candidate first."""
    specs = (
        ("top_rim", 0.025, 0.0),
        ("top_rim_deep", 0.040, 0.0),
        ("top_rim_yaw", 0.025, np.radians(25.0)),
    )
    return [rim_grasp(env, object_id, depth=depth, yaw=yaw, name=name) for name, depth, yaw in specs][:n]


def slot_poses(env, object_id):
    """Rack slot poses for this object from the arrangement module (orientation policy
    lives there: open containers face down when they can be side-grasped)."""
    from ..arrangement import slot_poses_for

    return slot_poses_for(env, object_id)


def scripted_arrangements(env, object_ids, n=10, mode="joint"):
    """Rack-slot assignments until the arrangement module exists.

    Greedy gives each object, in the given order, the nearest slot still free.
    Joint enumerates distinct slot assignments and ranks them by the sum of
    those distances. Neither score is the proposal's NDF energy.
    """
    tables = {oid: slot_poses(env, oid) for oid in object_ids}
    names = list(next(iter(tables.values())).keys())

    def placement(oid, name):
        here = env.get_object_pose(oid)[0][:2]
        transform = tables[oid][name]
        dist = float(np.linalg.norm(transform[:3, 3][:2] - here))
        return Placement(object_id=oid, T_world_obj=transform, slot=name, energy=dist), dist

    if mode == "greedy":
        taken = set()
        placements = []
        energy = 0.0
        for oid in object_ids:
            choices = []
            for name in names:
                if name in taken:
                    continue
                made, dist = placement(oid, name)
                choices.append((dist, name, made))
            choices.sort(key=lambda item: item[0])
            dist, name, made = choices[0]
            taken.add(name)
            placements.append(made)
            energy += dist
        return [Arrangement(placements=placements, energy=energy, order=list(object_ids))]

    rows = []
    for chosen in permutations(names, len(object_ids)):
        placements = []
        energy = 0.0
        for oid, name in zip(object_ids, chosen):
            made, dist = placement(oid, name)
            placements.append(made)
            energy += dist
        rows.append(Arrangement(placements=placements, energy=energy, order=None))
    rows.sort(key=lambda row: row.energy)
    return rows[:n]


def ask_grasps(env, object_id, n=4):
    from ..grasp import propose_grasps

    try:
        found = propose_grasps(env, object_id, n=n)
    except NotImplementedError:
        found = fixed_grasps(env, object_id, n=n)
    return list(found)[:n]


def ask_arrangements(env, object_ids, n, mode):
    from ..arrangement import propose_arrangements

    try:
        found = propose_arrangements(env, list(object_ids), n=n, mode=mode)
    except NotImplementedError:
        found = scripted_arrangements(env, object_ids, n=n, mode=mode)
    return list(found)[:n]


def blame(result, start_pos=None, end_pos=None, slot_pos=None):
    """Which module a failed option belongs to.

    An unreachable grasp pose is grasping. A path that does not survive contact
    checks is planning. After execution, a cup that never left its start is
    grasping, one that moved but missed the slot is planning, and one that
    reached the slot without staying there is placement.
    """
    if result is None:
        return "grasping"
    if result.status == "ik_failed" and result.phase in ("approach", "grasp", "lift"):
        return "grasping"
    if result.status == "execution" and result.phase == "lift":
        return "grasping"
    if result.status != "execution":
        return "planning"
    if start_pos is not None and end_pos is not None:
        moved = float(np.linalg.norm(end_pos[:2] - start_pos[:2]))
        if moved < 0.03:
            return "grasping"
        if slot_pos is not None and float(np.linalg.norm(end_pos[:2] - slot_pos[:2])) > 0.08:
            return "planning"
    return "placement"


def grasp_held(env, object_id, start_pos) -> bool:
    """True when the object is in the fingers and has left the table."""
    pos = env.get_object_pose(object_id)[0]
    return "finger" in env.object_supports(object_id) and float(pos[2]) > float(start_pos[2]) + 0.04


def seated(env, object_id):
    report = env.check_stability([object_id])[object_id]
    supports = env.object_supports(object_id)
    return report["stable"] and "rack" in supports and "finger" not in supports, supports


def orders_for(arrangement, object_ids):
    base = list(arrangement.order) if arrangement.order else list(object_ids)
    found = [base]
    if len(base) == 2:
        flipped = list(reversed(base))
        if flipped != base:
            found.append(flipped)
    else:
        for i in range(1, len(base)):
            rotated = base[i:] + base[:i]
            if rotated not in found:
                found.append(rotated)
    return found


def placements_for(env, object_id, preferred, taken, energy):
    """The assigned slot first, then every other free slot, nearest first."""
    tables = slot_poses(env, object_id)
    here = env.get_object_pose(object_id)[0][:2]
    ranked = sorted(tables, key=lambda name: float(np.linalg.norm(tables[name][:2, 3] - here)))
    names = []
    if preferred in tables and preferred not in taken:
        names.append(preferred)
    names += [name for name in ranked if name not in taken and name not in names]
    return [
        Placement(object_id=object_id, T_world_obj=tables[name], slot=name, energy=energy)
        for name in names
    ]


def execute_option(env, grasp, placement, seed, planner):
    """Plan, then execute. Returns whether the cup stayed in the slot, plus timings.

    ``plan_s`` is the search time. ``forbidden`` counts control steps whose contacts
    ``forbidden_contacts`` rejects while the trajectory runs. ``dropped`` is a cup
    that left the fingers and did not stay in the slot.
    """
    before = env.get_state()
    start_pos = env.get_object_pose(grasp.object_id)[0].copy()
    started = time.perf_counter()
    result = plan_pick_place(env, grasp, placement, seed=seed, planner=planner)
    stats = {"plan_s": time.perf_counter() - started, "forbidden": 0, "dropped": False}
    if not result.ok:
        return False, result, before, start_pos, start_pos, stats
    pairs = list(zip(result.joint_traj, result.gripper_cmds))
    check_at = int((result.extra or {}).get("held_check") or 0)
    if not 0 < check_at < len(pairs):
        check_at = len(pairs)
    seat = None
    close_origin = None
    close_shift = 0.0
    closing = False
    release_q = None
    clear = False
    prev_width = GRIPPER_OPEN
    prev_jaw = GRIPPER_OPEN

    def fingers_on():
        names = set()
        for contact in env.get_contacts():
            bodies = (contact["body1"], contact["body2"])
            if grasp.object_id not in bodies:
                continue
            for body in bodies:
                if "finger" in body:
                    names.add(body)
        return names

    def run(segment, check_shift):
        nonlocal seat, close_origin, close_shift, closing, release_q, clear, prev_width, prev_jaw
        for q, width in segment:
            planned = float(width)
            cmd = planned if seat is None else max(planned, seat)
            q_use = np.asarray(q, dtype=np.float64)
            # Only the real release, after the lift, may hold the arm while the fingers open.
            if not check_shift and planned > prev_width + 1e-4 and release_q is None:
                release_q = q_use.copy()
                # Finish the descent before the fingers move, so the dish is in the slot
                # rather than still swinging with the arm.
                for _ in range(40):
                    if float(np.max(np.abs(env.arm_q - release_q))) < 0.008:
                        break
                    env.step(release_q, cmd)
            if not check_shift and release_q is not None and not clear:
                jaw_now = env.gripper_width
                open_enough = jaw_now > (seat or 0.0) + 0.015 and jaw_now > 0.02
                if np.linalg.norm(q_use - release_q) > 1e-3 and (fingers_on() or not open_enough):
                    q_use = release_q
                    cmd = min(GRIPPER_OPEN, max(cmd, jaw_now + 0.002))
                elif open_enough and not fingers_on():
                    clear = True
            held = None if clear else grasp.object_id if (seat is not None or cmd < GRIPPER_OPEN - 0.005) else None
            for _ in range(4):
                env.step(q_use, cmd)
                if any(c["dist"] <= DIST_TOL for c in env.forbidden_contacts(held)):
                    stats["forbidden"] += 1
                if np.max(np.abs(env.arm_q - q_use)) > 0.03:
                    env.step(q_use, cmd)
                names = fingers_on()
                jaw = env.gripper_width
                # Pads have met the dish and are no longer closing onto it.
                if (seat is None and len(names) >= 2 and jaw < 0.012
                        and jaw > cmd + 0.001 and jaw >= prev_jaw - 0.0002):
                    seat = max(jaw - 0.0003, 0.001)
                prev_jaw = jaw
                if check_shift and planned < prev_width - 1e-5:
                    pos = env.get_object_pose(grasp.object_id)[0]
                    if close_origin is None:
                        close_origin = pos.copy()
                        closing = True
                    elif closing:
                        close_shift = max(close_shift, float(np.linalg.norm(pos[:2] - close_origin[:2])))
            if check_shift and closing and planned >= prev_width - 1e-5:
                closing = False
            prev_width = planned

    run(pairs[:check_at], True)
    stats["close_shift"] = close_shift
    stats["seat"] = seat
    stats["jaw"] = env.gripper_width
    held_ok = grasp_held(env, grasp.object_id, start_pos) and close_shift <= 0.003
    if check_at < len(pairs) and not held_ok:
        end_pos = env.get_object_pose(grasp.object_id)[0].copy()
        result.status = "execution"
        result.phase = "lift"
        result.reason = "grasp shifted the object" if close_shift > 0.003 else "grasp did not hold"
        stats["dropped"] = True
        env.set_state(before)
        return False, result, before, start_pos, end_pos, stats
    run(pairs[check_at:], False)
    env.settle(300)
    end_pos = env.get_object_pose(grasp.object_id)[0].copy()
    ok, supports = seated(env, grasp.object_id)
    target_up = placement.T_world_obj[:3, 2]
    actual_up = env.T_world_obj(grasp.object_id)[:3, 2]
    alignment = float(actual_up @ target_up)
    moved = float(np.linalg.norm(end_pos[:2] - start_pos[:2]))
    stats["dropped"] = (not ok) and ("finger" not in supports) and end_pos[2] < 0.04 and moved > 0.03
    if ok and alignment > 0.9 and "table" not in supports:
        return True, result, before, start_pos, end_pos, stats
    result.status = "execution"
    if ok and alignment <= 0.9:
        tilt = np.degrees(np.arccos(np.clip(alignment, -1.0, 1.0)))
        result.reason = f"object settled {tilt:.1f} deg from the target orientation (supports={supports})"
    elif ok:
        result.reason = f"object still rests on the table (supports={supports})"
    else:
        result.reason = f"executed but not left stable on the rack (supports={supports})"
    result.phase = "release"
    env.set_state(before)
    return False, result, before, start_pos, end_pos, stats


def place_object(env, object_id, placements, attempts, budget, seed, planner, already_placed):
    grasps = ask_grasps(env, object_id, n=8)
    if not grasps:
        attempts.append({"object": object_id, "module": "grasping", "ok": False,
                         "reason": "no grasp candidates"})
        return False
    if not placements:
        attempts.append({"object": object_id, "module": "placement", "ok": False,
                         "reason": "no free rack slot"})
        return False
    missed = set()
    for placement in placements:
        for grasp in grasps:
            if grasp.name in missed:
                continue
            if not grasp.feasible_at(placement.T_world_obj):
                # The gripper would point up at the target (e.g. a top rim pinch with an
                # inverted placement); no planner can execute that, so do not spend budget.
                attempts.append({"object": object_id, "slot": placement.slot, "grasp": grasp.name,
                                 "ok": False, "module": "grasping", "phase": "release",
                                 "status": "infeasible", "reason": "gripper would point up at the target",
                                 "placed_before": list(already_placed)})
                continue
            if budget["used"] >= budget["limit"]:
                attempts.append({
                    "object": object_id, "module": "planning", "ok": False,
                    "slot": placement.slot, "phase": "", "status": "budget",
                    "reason": "budget exhausted", "placed_before": list(already_placed),
                })
                return False
            budget["used"] += 1
            ok, result, _before, start_pos, end_pos, stats = execute_option(
                env, grasp, placement, seed + budget["used"], planner,
            )
            attempts.append({
                "object": object_id,
                "slot": placement.slot,
                "grasp": grasp.name,
                "ok": ok,
                "module": None if ok else blame(result, start_pos, end_pos, placement.T_world_obj[:3, 3]),
                "phase": result.phase,
                "status": result.status,
                "reason": "" if ok else result.reason,
                "placed_before": list(already_placed),
                "plan_s": stats["plan_s"],
                "forbidden": stats["forbidden"],
                "dropped": stats["dropped"],
            })
            if ok:
                return True
            if result.phase == "lift" and result.reason in ("grasp did not hold", "grasp shifted the object"):
                missed.add(grasp.name)
                print(f"  grasp {grasp.name} on {object_id}: {result.reason}; trying another grasp")
    return False


def _side_score(env, object_id: str) -> float:
    from ..grasp import propose_grasps

    sides = [g for g in propose_grasps(env, object_id, n=12) if g.name.startswith("side")]
    return max((g.score for g in sides), default=-1e9)


def reorient_for_side_grasp(env, object_id, seed, planner, budget, attempts):
    """Turn a cup on the table when its face-down goal needs a side grasp that is blocked.

    A neighbour, or a handle facing the robot, can make every horizontal side grasp
    collide. The cup is picked with a top rim pinch and set back down at the yaw where
    a side grasp is free. Returns None when the object is not being inverted or a side
    grasp is already free. A failed search is recorded and the caller still tries to place.
    """
    from ..arrangement import target_orientation
    from ..grasp import propose_grasps

    if target_orientation(env, object_id) != "inverted":
        return None
    before = _side_score(env, object_id)
    if before >= 0.0:
        return None

    state = env.get_state()
    pos = env.get_object_pose(object_id)[0].copy()
    pos[2] = 0.0
    best = (before, None, None)
    for k in range(12):
        yaw = k * np.pi / 6
        env.set_object_T(object_id, pose_to_mat(pos, euler_xyz_to_quat(0.0, 0.0, yaw)))
        score = _side_score(env, object_id)
        if score > best[0]:
            best = (score, env.T_world_obj(object_id).copy(), yaw)
    env.set_state(state)

    report = {"object": object_id, "score_before": before, "ok": False, "slot": "table"}
    if best[1] is None or best[0] < 0.0:
        report["reason"] = "no yaw gives a free side grasp"
        attempts.append({**report, "module": "grasping", "phase": "regrasp", "status": "failed",
                         "placed_before": []})
        print(f"  regrasp {object_id}: FAILED: {report['reason']}")
        return report

    rims = [g for g in propose_grasps(env, object_id, n=12) if g.name.startswith("top_rim") and g.score > 0]
    if not rims:
        report["reason"] = "no reachable rim pinch for the regrasp"
        attempts.append({**report, "module": "grasping", "phase": "regrasp", "status": "failed",
                         "grasp": "", "placed_before": []})
        print(f"  regrasp {object_id}: FAILED: {report['reason']}")
        return report
    if budget["used"] >= budget["limit"]:
        report["reason"] = "budget exhausted"
        report["stop"] = True
        attempts.append({**report, "module": "planning", "phase": "regrasp", "status": "budget",
                         "grasp": rims[0].name, "placed_before": []})
        print(f"  regrasp {object_id}: FAILED: {report['reason']}")
        return report

    budget["used"] += 1
    staging = Placement(object_id=object_id, T_world_obj=best[1], slot="table", energy=0.0)
    started = time.perf_counter()
    result = plan_pick_place(env, rims[0], staging, seed=seed, planner=planner)
    report["plan_s"] = time.perf_counter() - started
    report["grasp"] = rims[0].name
    if not result.ok:
        report["reason"] = result.reason
        attempts.append({
            "object": object_id, "slot": "table", "grasp": rims[0].name, "ok": False,
            "module": "planning", "phase": "regrasp", "status": result.status,
            "reason": report["reason"], "placed_before": [], "plan_s": report["plan_s"],
            "score_before": before,
        })
        print(f"  regrasp {object_id}: FAILED: {report['reason']}")
        return report

    env.follow_trajectory(result.joint_traj, result.gripper_cmds, steps_per_waypoint=4)
    env.settle(300)
    after = _side_score(env, object_id)
    report.update(ok=after > before, yaw_deg=float(np.degrees(best[2])), score_after=after)
    if not report["ok"]:
        # A turn that leaves the cup tipped blocks every later grasp. Put the spawn pose back.
        env.set_state(state)
        report["reason"] = "turned, but no side grasp became free"
    attempts.append({
        "object": object_id, "slot": "table", "grasp": rims[0].name, "ok": report["ok"],
        "module": None if report["ok"] else "grasping", "phase": "regrasp",
        "status": "ok" if report["ok"] else "execution",
        "reason": "" if report["ok"] else report["reason"],
        "placed_before": [], "plan_s": report["plan_s"],
        "score_before": before, "score_after": after,
    })
    if report["ok"]:
        print(f"  regrasp {object_id}: turned to yaw {report['yaw_deg']:.0f} deg with {report['grasp']} "
              f"(side score {before:.1f} -> {after:.1f}, plan {report['plan_s']:.1f}s)")
    else:
        print(f"  regrasp {object_id}: FAILED: {report['reason']}")
    return report


def prepare_side_grasps(env, object_ids, seed, planner, budget, attempts):
    """Turn every cup that needs it, before slot goals are chosen.

    The rack yaw is computed from the grasp that is free now, so the turn has to
    happen first. Later order retries restore this turned scene, not the spawn yaw.
    """
    reports = []
    for object_id in object_ids:
        turned = reorient_for_side_grasp(env, object_id, seed, planner, budget, attempts)
        if turned is None:
            continue
        reports.append(turned)
        if turned.get("stop"):
            break
    return reports


def run_arrangement(env, order, by_id, attempts, budget, seed, planner, mode):
    """Place every object. A dish that cannot be grasped yet waits while the others go in.

    Already seated dishes stay in the rack. The failed dish is tried again after them,
    against the free slots, and only then does this order stop.
    """
    taken = set()
    placed = []
    postponed = set()
    remaining = list(order)
    while remaining:
        object_id = remaining.pop(0)
        preferred = by_id[object_id].slot
        placements = placements_for(env, object_id, preferred, taken, by_id[object_id].energy)
        if place_object(env, object_id, placements, attempts, budget, seed, planner, placed):
            taken.add(attempts[-1]["slot"])
            placed.append(object_id)
            continue
        if attempts and attempts[-1].get("reason") == "budget exhausted":
            return placed
        if object_id not in postponed:
            postponed.add(object_id)
            remaining.append(object_id)
            print(f"  {object_id} could not be placed yet; the other dishes go first")
            continue
        return placed
    return placed


def run_episode(env, budget: int = 50, mode: str = "joint", planner: str = "rrt") -> dict:
    """Run one episode. ``mode`` is ``greedy`` or ``joint``. ``planner`` is ``rrt``, ``ompl``, or ``diffusion``."""
    if mode not in ("greedy", "joint"):
        raise ValueError(f"mode must be greedy or joint, got {mode!r}")
    object_ids = list(env.object_ids)
    attempts = []
    counter = {"used": 0, "limit": int(budget)}
    regrasps = prepare_side_grasps(env, object_ids, seed=0, planner=planner, budget=counter, attempts=attempts)
    start = env.get_state()
    success_order = None
    winning_energy = None
    placed = []
    orders_tried = []
    predicted_energy = None

    if mode == "joint":
        arrangements = ask_arrangements(env, object_ids, n=6, mode="joint")
        candidates = []
        for arrangement in arrangements:
            by_id = {item.object_id: item for item in arrangement.placements}
            for order in orders_for(arrangement, object_ids):
                candidates.append((order, by_id, arrangement.energy))
    else:
        candidates = []
        for order in orders_for(Arrangement(placements=[], order=list(object_ids)), object_ids):
            for arrangement in ask_arrangements(env, list(order), n=1, mode="greedy"):
                by_id = {item.object_id: item for item in arrangement.placements}
                use = list(arrangement.order) if arrangement.order else list(order)
                candidates.append((use, by_id, arrangement.energy))

    if candidates:
        predicted_energy = candidates[0][2]

    for order, by_id, energy in candidates:
        if counter["used"] >= counter["limit"]:
            break
        env.set_state(start)
        orders_tried.append(list(order))
        placed = run_arrangement(env, order, by_id, attempts, counter, seed=0, planner=planner, mode=mode)
        if placed == list(order):
            success_order = list(order)
            winning_energy = energy
            break
        placed = []

    if success_order is None:
        stable = {oid: False for oid in object_ids}
        env.set_state(start)
    else:
        stable = {oid: seated(env, oid)[0] for oid in object_ids}
    last_bad = next((row for row in reversed(attempts) if not row["ok"] and "plan_s" in row), None)
    if last_bad is None:
        last_bad = next((row for row in reversed(attempts) if not row["ok"]), None)
    return {
        "success": success_order is not None,
        "mode": mode,
        "planner": planner,
        "order": success_order,
        "orders_tried": orders_tried,
        "placed": placed if success_order else [],
        "predicted_energy": predicted_energy,
        "energy": winning_energy,
        "attempts": attempts,
        "budget_used": counter["used"],
        "retries": sum(1 for row in attempts if not row["ok"] and "plan_s" in row),
        "plan_s": float(sum(row.get("plan_s", 0.0) for row in attempts)),
        "forbidden": int(sum(row.get("forbidden", 0) for row in attempts)),
        "dropped": int(sum(1 for row in attempts if row.get("dropped"))),
        "stable": stable,
        "failure": None if success_order else (last_bad["module"] if last_bad else "planning"),
        "reason": "" if success_order else (last_bad["reason"] if last_bad else "no arrangements"),
        "regrasps": regrasps,
    }
