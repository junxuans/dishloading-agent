"""Pick-and-place to fixed goals with layered fallbacks, no simulator resets.

Each object has a fixed goal pose (``Goal``). For one object the coordinator escalates:

1. **New path**: re-plan the same grasp and goal with other planner seeds.
2. **New goal yaw** (only for rotationally symmetric objects, ``Goal.yaw_free``): the
   goal position and uprightness are fixed, but turning a plain bowl about its own axis
   does not change the arrangement, so the hand may face another way.
3. **New grasp**: the next LNDF candidate (ranked by LNDF loss).
4. **New LNDF prediction**: re-run LNDF with another random seed on the object's
   *current* point cloud, excluding grasps that already failed.

Execution is checked, not assumed. After the lift the object must be in the fingers; if
not, the gripper opens, the arm backs off, the object is observed again and the next
grasp is tried from wherever the object now is. If the object is held but slipped in
the hand, the actual in-hand pose is measured and the rest of the motion is re-planned
with it (``plan_place``). If that fails, the object is set back down on the table and
another grasp is tried. After release the object must rest stably in the rack.

Nothing calls ``env.set_state`` to undo a failed execution: every retry starts from the
physical state the last attempt left behind. (Planning itself snapshots and restores
state, which is only collision checking.)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..contracts import GRIPPER_OPEN, Grasp, Placement, euler_xyz_to_quat, pose_to_mat
from .pick_place import ik_to_tcp, plan_pick_place, plan_place
from .rrt import DIST_TOL

STEPS_PER_WAYPOINT = 4
MAX_HANG_DEG = 40.0
MAX_PLACED_TILT_DEG = 10.0   # a placed object must be this close to its upright goal          # in-hand tilt beyond which a grasp is put back and another one tried


@dataclass
class Goal:
    """Fixed target for one object: world pose, and whether its yaw is free (symmetric object)."""
    object_id: str
    T_world_obj: np.ndarray
    yaw_free: bool = False
    slot: str = ""


@dataclass
class Budget:
    plans: int = 150             # planner calls per episode
    executions: int = 15         # executed pick attempts per episode
    plans_per_object: int = 60
    exec_per_object: int = 6
    lndf_rounds: int = 3         # LNDF predictions per object
    seeds: tuple = (0, 1, 2)     # planner seeds per (grasp, goal pose, release height)
    yaw_offsets_deg: tuple = (0.0, 45.0, -45.0, 90.0, -90.0, 180.0)
    place_heights: tuple = (0.01, 0.03, 0.05)   # release this far above the goal
    # False = baseline: same planning ladder, but the plan is executed once open-loop (no
    # lift/hold/carry checks, no in-hand re-plan, no guarded release, no second execution).
    closed_loop: bool = True
    used_plans: int = 0
    used_exec: int = 0
    obj_plans: int = 0
    obj_exec: int = 0

    def start_object(self):
        self.obj_plans = 0
        self.obj_exec = 0

    def can_plan(self) -> bool:
        return self.used_plans < self.plans and self.obj_plans < self.plans_per_object

    def can_execute(self) -> bool:
        return self.used_exec < self.executions and self.obj_exec < self.exec_per_object

    def spend_plan(self):
        self.used_plans += 1
        self.obj_plans += 1

    def spend_exec(self):
        self.used_exec += 1
        self.obj_exec += 1


PICK_PHASES = ("approach", "grasp", "lift")


@dataclass
class Log:
    rows: List[dict] = field(default_factory=list)

    def add(self, **row):
        self.rows.append(row)
        tag = "ok" if row.get("ok") else "FAIL"
        bits = " ".join(f"{k}={v}" for k, v in row.items() if k not in ("ok", "event", "object"))
        print(f"  [{row.get('object')}] {row.get('event')} {tag} {bits}", flush=True)


def _rotz(yaw):
    return pose_to_mat(np.zeros(3), euler_xyz_to_quat(0.0, 0.0, yaw))


def goal_poses(env, goal: Goal, grasp: Grasp, offsets_deg) -> List[tuple]:
    """Goal poses to try with this grasp: the fixed pose, or yaw variants for symmetric objects.

    For a free yaw the first variant turns the object so the hand (the TCP's azimuth about the
    object axis) points from the goal toward the robot base, where the arm reaches from.
    """
    if not goal.yaw_free:
        return [(0.0, goal.T_world_obj)]
    T = goal.T_world_obj
    tcp = grasp.T_obj_tcp[:3, 3]
    az_obj = float(np.arctan2(tcp[1], tcp[0])) if np.hypot(tcp[0], tcp[1]) > 1e-3 else 0.0
    base_dir = -T[:2, 3]
    want = float(np.arctan2(base_dir[1], base_dir[0]))
    yaw_now = float(np.arctan2(T[1, 0], T[0, 0]))
    out = []
    for off in offsets_deg:
        yaw = want - az_obj + np.radians(off)
        Tg = T.copy()
        Tg[:3, :3] = _rotz(yaw)[:3, :3] @ _rotz(-yaw_now)[:3, :3] @ T[:3, :3]
        out.append((off, Tg))
    return out


def follow(env, traj, grips, held: Optional[str], stats: dict, open_w: float = GRIPPER_OPEN,
           abort_on_drop: bool = False) -> Optional[int]:
    """Servo a trajectory, counting control steps with forbidden contacts.

    The object counts as carried (finger contacts allowed) while the command is below the
    pre-grasp opening ``open_w``. With ``abort_on_drop`` the arm stops at the first waypoint
    where ``held`` is no longer between both fingers; the waypoint index is returned.
    """
    for i, (q, g) in enumerate(zip(traj, grips)):
        for _ in range(STEPS_PER_WAYPOINT):
            env.step(q, g)
            carrying = held if g < open_w - 0.002 else None
            if carrying is None and held is not None and fingers_touching(env, held):
                stats["open_touch"] = stats.get("open_touch", 0) + 1     # fingers on it while open
            bad = [c for c in env.forbidden_contacts(carrying) if c["dist"] <= DIST_TOL]
            if bad:
                stats["forbidden"] = stats.get("forbidden", 0) + 1
                kinds = stats.setdefault("forbidden_kinds", {})
                for c in bad:
                    key = f"{c['body1']}-{c['body2']}"
                    kinds[key] = kinds.get(key, 0) + 1
        if abort_on_drop and not in_fingers(env, held):
            return i
    return None


def tilt_deg(env, object_id: str) -> float:
    return float(np.degrees(np.arccos(np.clip(env.T_world_obj(object_id)[2, 2], -1.0, 1.0))))


def cartesian(env, delta, gripper: float, n: int = 1, servo_steps: int = 6) -> bool:
    """Move the TCP by ``delta`` (world, m) in ``n`` straight-line IK steps at fixed orientation."""
    T0 = env.T_world_tcp()
    for i in range(1, n + 1):
        T = T0.copy()
        T[:3, 3] += np.asarray(delta, dtype=np.float64) * i / n
        q, ok, _, _ = ik_to_tcp(env, T, env.arm_q)
        if not ok:
            return False
        for _ in range(servo_steps):
            env.step(q, gripper)
    return True


def fingers_touching(env, object_id: str) -> List[str]:
    names = set()
    for c in env.get_contacts():
        bodies = (c["body1"], c["body2"])
        if object_id in bodies:
            names.update(b for b in bodies if "finger" in b)
    return sorted(names)


def _center_on_grasp(env, object_id: str, T_obj_tcp: np.ndarray, width: float) -> float:
    """Slide the open hand along its closing axis back to the grasp's pose relative to the object.

    During set-down the object shifts a few mm in the hand; recentering puts the full opening
    clearance on both sides of the wall again. Returns the correction applied (m).
    """
    want = (env.T_world_obj(object_id) @ T_obj_tcp)[:3, 3]
    T = env.T_world_tcp()
    y = T[:3, 1]
    d = float(np.dot(want - T[:3, 3], y))
    if abs(d) > 0.0005:
        cartesian(env, d * y, width, n=2, servo_steps=8)
    return d


def _slide_clear(env, object_id: str, width: float) -> bool:
    """Try small shifts both ways along the closing axis; keep the first that frees the object."""
    y = env.T_world_tcp()[:3, 1]
    for step in (0.002, -0.002, 0.004, -0.004):
        cartesian(env, step * y, width, servo_steps=8)
        if not fingers_touching(env, object_id):
            return True
        cartesian(env, -step * y, width, servo_steps=8)
    return False


def release(env, object_id: str, pinch: float, open_w: float, log: "Log", grasp_name: str,
            T_obj_tcp: Optional[np.ndarray] = None) -> dict:
    """Set the object down, open, make sure the fingers are clear, retreat along the approach axis.

    * Guarded set-down: lower in 1.5 mm steps until the object rests on something other than the
      fingers (rack or table), so it is supported before the pads let go and does not swing.
    * Open slowly at that pose. If a pad still touches the object (it shifted in the hand
      during set-down), slide the hand along the closing axis back to the grasp's pose
      relative to the object, then try small shifts either way.
    * Retreat in 1 cm straight-line steps back along the approach axis. If the object rises
      with the hand it is caught on a pad: go back down, recenter / slide clear, and continue.
    """
    report = {"lowered_mm": 0, "shifts": 0, "caught": 0}
    for j in range(25):
        if any(s != "finger" for s in env.object_supports(object_id)):
            break
        z0 = float(env.T_world_tcp()[2, 3])
        if not cartesian(env, (0, 0, -0.0015), pinch, servo_steps=8):
            break
        report["lowered_mm"] = round(report["lowered_mm"] + (z0 - float(env.T_world_tcp()[2, 3])) * 1000, 1)
    for _ in range(10):
        env.step(env.arm_q, pinch)
    start = env.gripper_width
    for i in range(40):
        env.step(env.arm_q, start + (open_w - start) * (i + 1) / 40)
    for _ in range(15):
        env.step(env.arm_q, open_w)
    width = open_w
    if T_obj_tcp is not None and fingers_touching(env, object_id):
        report["recenter_mm"] = round(_center_on_grasp(env, object_id, T_obj_tcp, width) * 1000, 1)
    if fingers_touching(env, object_id):
        report["shifts"] += 1
        _slide_clear(env, object_id, width)
    approach = env.T_world_tcp()[:3, 2]
    back = -approach / max(np.linalg.norm(approach), 1e-9)
    z_rest = float(env.T_world_obj(object_id)[2, 3])
    for step in range(10):
        if not cartesian(env, 0.01 * back, width, servo_steps=6):
            break
        lifted = float(env.T_world_obj(object_id)[2, 3]) > z_rest + 0.004
        touching = fingers_touching(env, object_id)
        if lifted and touching and report["caught"] < 3:
            # Never open wider than the pre-grasp opening here: in a narrow cup that drives the
            # inner finger into the far wall and tips the cup. Go back down and slide clear.
            report["caught"] += 1
            cartesian(env, -0.01 * back, width, servo_steps=10)
            env.settle(20)
            if T_obj_tcp is not None:
                _center_on_grasp(env, object_id, T_obj_tcp, width)
            if fingers_touching(env, object_id):
                _slide_clear(env, object_id, width)
            env.settle(30)
            z_rest = float(env.T_world_obj(object_id)[2, 3])
    report["touching_after"] = fingers_touching(env, object_id)
    log.add(event="release", object=object_id, grasp=grasp_name, ok=not report["touching_after"], **report)
    return report


def execute_place(env, traj, grips, object_id: str, open_w: float, stats: dict, log: "Log",
                  grasp_name: str, T_obj_tcp: Optional[np.ndarray] = None) -> str:
    """Carry (stopping at once if the object drops), then the guarded release. -> ``released`` | ``dropped``."""
    i_open = next((i for i in range(1, len(grips)) if grips[i] > grips[i - 1] + 1e-6), len(grips))
    pinch = float(grips[max(i_open - 1, 0)])
    dropped = follow(env, traj[:i_open], grips[:i_open], object_id, stats, open_w=open_w, abort_on_drop=True)
    if dropped is not None:
        frac = dropped / max(i_open, 1)
        log.add(event="carry", object=object_id, grasp=grasp_name, ok=False,
                reason=f"dropped at {frac:.0%} of the carry", z=round(float(env.T_world_obj(object_id)[2, 3]), 3))
        stats["dropped"] = True
        back_off(env, object_id, open_w)
        env.settle(150)
        return "dropped"
    release(env, object_id, pinch, open_w, log, grasp_name, T_obj_tcp=T_obj_tcp)
    return "released"


def in_fingers(env, object_id: str) -> bool:
    names = set()
    for c in env.get_contacts():
        bodies = (c["body1"], c["body2"])
        if object_id in bodies:
            names.update(b for b in bodies if "finger" in b)
    return len(names) >= 2


def held(env, object_id: str, start_z: float) -> bool:
    return in_fingers(env, object_id) and float(env.get_object_pose(object_id)[0][2]) > start_z + 0.04


def seated(env, object_id: str):
    report = env.check_stability([object_id])[object_id]
    supports = env.object_supports(object_id)
    return bool(report["stable"]) and "rack" in supports and "finger" not in supports, supports


def back_off(env, object_id: str, width: float = GRIPPER_OPEN):
    """Open the hand to ``width`` and move straight up 8 cm, away from what the attempt left behind."""
    start = env.gripper_width
    for i in range(30):
        env.step(env.arm_q, start + (width - start) * min(1.0, (i + 1) / 20))
    T = env.T_world_tcp()
    T[2, 3] += 0.08
    q, ok, _, _ = ik_to_tcp(env, T, env.arm_q)
    if ok:
        env.move_to(q, gripper=width, max_steps=150)


def pose_change(T_a, T_b):
    dp = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    R = T_a[:3, :3].T @ T_b[:3, :3]
    da = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return dp, da


def put_back(env, grasp_now: Grasp, T_table: np.ndarray, budget: Budget, log: Log) -> bool:
    """Set a held object back down on the table near where it came from."""
    for dx, dy in ((0, 0), (0.0, 0.06), (0.06, 0.0), (0.0, -0.06)):
        T = T_table.copy()
        T[0, 3] += dx
        T[1, 3] += dy
        budget.spend_plan()
        res = plan_place(env, grasp_now, Placement(grasp_now.object_id, T, slot="table"), seed=budget.used_plans)
        if res.ok:
            execute_place(env, res.joint_traj, res.gripper_cmds, grasp_now.object_id, grasp_now.width, {},
                          log, grasp_now.name, T_obj_tcp=grasp_now.T_obj_tcp)
            env.settle(100)
            log.add(event="put_back", object=grasp_now.object_id, ok=True)
            return True
    back_off(env, grasp_now.object_id, grasp_now.width)
    env.settle(100)
    log.add(event="put_back", object=grasp_now.object_id, ok=False, reason="no path; opened in place")
    return False


def plan_ladder(env, grasp: Grasp, goal: Goal, budget: Budget, log: Log, planner: str, plan_fn,
                event: str = "plan"):
    """Path fallbacks for one grasp: goal yaw (symmetric objects) x release height x planner seed.

    ``plan_fn(T_goal, place_z, seed)`` -> MotionResult. Stops early when the failure is
    on the pickup side (approach / grasp / lift IK or straight-line collision): no goal
    change can fix it, so the caller moves on to the next grasp. Another seed only helps a
    free-space search (approach / transport), not an IK failure or a blocked straight move.
    Returns (MotionResult, T_goal) or None.
    """
    oid = grasp.object_id
    for off, T_goal in goal_poses(env, goal, grasp, budget.yaw_offsets_deg):
        if not grasp.feasible_at(T_goal):
            continue
        for z in budget.place_heights:
            for seed in budget.seeds:
                if not budget.can_plan():
                    log.add(event=event, object=oid, grasp=grasp.name, ok=False, reason="plan budget exhausted")
                    return None
                budget.spend_plan()
                t0 = time.perf_counter()
                res = plan_fn(T_goal, z, seed)
                log.add(event=event, object=oid, grasp=grasp.name, yaw_off=off, place_z=z, seed=seed, ok=res.ok,
                        phase="" if res.ok else res.phase, reason="" if res.ok else res.reason,
                        plan_s=round(time.perf_counter() - t0, 2))
                if res.ok:
                    return res, T_goal
                pick_side = res.phase in PICK_PHASES and res.phase != "approach" or (
                    res.phase == "approach" and res.status == "ik_failed")
                if pick_side:
                    return None
                searched = res.phase in ("approach", "transport") and res.status != "ik_failed"
                if not searched:
                    break          # IK or a straight move: other seeds give the same answer
            # next release height
    return None


class StuckOnGripper(RuntimeError):
    """An object could not be shaken off the hand; the episode cannot continue physically."""


def free_hand(env, log: Log):
    """Before planning, make sure no object is stuck on or hanging from the hand.

    A failed release can leave an object hooked on a finger; it is carried along and every
    plan then starts "in collision". Applied in both coordinator modes (it is not one of the
    evaluated recoveries, just keeps one failure from freezing the robot): open fully,
    back off upward, let the object drop, settle, and re-observe from wherever it lands.
    """
    for _ in range(2):
        stuck = [o for o in env.object_ids
                 if fingers_touching(env, o) or not any(s in ("table", "rack", "object")
                                                         for s in env.object_supports(o))]
        if not stuck:
            return
        oid = stuck[0]
        log.add(event="free_hand", object=oid, ok=True,
                reason=f"{stuck} on the hand or not resting; setting it down and releasing")
        if fingers_touching(env, oid):
            # Hooked on a finger (a finger inside a narrow cup holds it even when the jaw is
            # open). Lower the hand until the object rests on something, then do the guarded
            # release: recenter, slide clear, retreat.
            for _ in range(45):
                if any(s in ("table", "rack", "object") for s in env.object_supports(oid)):
                    break
                if not cartesian(env, (0, 0, -0.01), env.gripper_width, servo_steps=6):
                    break
                if not fingers_touching(env, oid):
                    break
            if fingers_touching(env, oid):
                T_rel = np.linalg.inv(env.T_world_obj(oid)) @ env.T_world_tcp()
                release(env, oid, env.gripper_width, env.gripper_width, log, "free_hand", T_obj_tcp=T_rel)
            if fingers_touching(env, oid):
                # Last resort: larger moves across the wall, each followed by a lift.
                y = env.T_world_tcp()[:3, 1]
                for d in (0.015, -0.015, 0.025, -0.025):
                    cartesian(env, d * y, env.gripper_width, n=3, servo_steps=6)
                    cartesian(env, (0, 0, 0.03), env.gripper_width, n=3, servo_steps=6)
                    env.settle(30)
                    if not fingers_touching(env, oid):
                        break
                    cartesian(env, (0, 0, -0.03), env.gripper_width, n=3, servo_steps=6)
                    cartesian(env, -d * y, env.gripper_width, n=3, servo_steps=6)
        back_off(env, oid, GRIPPER_OPEN)
        env.settle(300)
    still = [o for o in env.object_ids if fingers_touching(env, o)]
    if still:
        log.add(event="free_hand", object=still[0], ok=False, reason="object stuck on the gripper; cannot continue")
        raise StuckOnGripper(still[0])


def attempt(env, grasp: Grasp, goal: Goal, budget: Budget, log: Log, planner: str) -> str:
    """Plan (with path / yaw fallbacks) and execute one grasp.

    Returns ``placed``, ``no_plan``, ``grasp_failed``, ``slipped_put_back`` or ``not_seated``.
    """
    oid = grasp.object_id
    free_hand(env, log)
    T_pick = env.T_world_obj(oid).copy()
    if float((T_pick @ grasp.T_obj_tcp)[2, 2]) > 0.2:
        log.add(event="plan", object=oid, grasp=grasp.name, ok=False, reason="gripper would point up at pickup")
        return "no_plan"
    plan = plan_ladder(env, grasp, goal, budget, log, planner,
                       lambda T_goal, z, seed: plan_pick_place(env, grasp, Placement(oid, T_goal, slot=goal.slot),
                                                               seed=seed, planner=planner, place_z=z))
    if plan is None:
        return "no_plan"

    res, T_goal = plan
    budget.spend_exec()
    stats = {}
    if not budget.closed_loop:
        follow(env, res.joint_traj, res.gripper_cmds, oid, stats, open_w=grasp.width)
        env.settle(200)
        ok, supports = seated(env, oid)
        err = float(np.linalg.norm(env.get_object_pose(oid)[0][:2] - T_goal[:2, 3]))
        ok = ok and tilt_deg(env, oid) < MAX_PLACED_TILT_DEG and err < 0.03
        log.add(event="place", object=oid, grasp=grasp.name, ok=ok, supports=supports,
                goal_err_mm=round(err * 1000, 1), forbidden=stats.get("forbidden", 0),
                open_touch=stats.get("open_touch", 0), tilt=round(tilt_deg(env, oid), 1), open_loop=True)
        return "placed" if ok else "open_loop_failed"
    k = int(res.extra["held_check"])
    start_z = float(T_pick[2, 3])
    follow(env, res.joint_traj[:k], res.gripper_cmds[:k], oid, stats, open_w=grasp.width)
    if not held(env, oid, start_z):
        z = float(env.get_object_pose(oid)[0][2])
        log.add(event="lift", object=oid, grasp=grasp.name, ok=False, reason=f"not in fingers (z={z:.3f})",
                forbidden=stats.get("forbidden", 0), open_touch=stats.get("open_touch", 0))
        back_off(env, oid, grasp.width)
        env.settle(100)
        return "grasp_failed"

    # Hold still until the object stops swinging in the hand (up to 1 s), then measure it.
    pinch_cmd = float(res.gripper_cmds[k - 1])
    for _ in range(5):
        t0 = tilt_deg(env, oid)
        for _ in range(10):
            env.step(env.arm_q, pinch_cmd)
        if abs(tilt_deg(env, oid) - t0) < 1.0:
            break
    if not in_fingers(env, oid):
        log.add(event="hold", object=oid, grasp=grasp.name, ok=False, reason="slipped out while holding still")
        back_off(env, oid, grasp.width)
        env.settle(150)
        return "grasp_failed"
    swing = tilt_deg(env, oid)
    if swing > MAX_HANG_DEG:
        # Hanging off the pinch at a steep angle: it will swing out during the carry and
        # cannot be set down upright. Put it back and try another grasp.
        log.add(event="hold", object=oid, grasp=grasp.name, ok=False,
                reason=f"object hangs {swing:.0f} deg in the hand; putting it back")
        T_meas0 = np.linalg.inv(env.T_world_obj(oid)) @ env.T_world_tcp()
        put_back(env, Grasp(object_id=oid, T_obj_tcp=T_meas0, width=grasp.width, name=grasp.name),
                 T_pick, budget, log)
        return "slipped_put_back"

    # Measure where the object actually sits in the hand.
    T_meas = np.linalg.inv(env.T_world_obj(oid)) @ env.T_world_tcp()
    dp, da = pose_change(T_meas, grasp.T_obj_tcp)
    rest = (res.joint_traj[k:], res.gripper_cmds[k:])
    in_hand = T_meas        # where the object actually sits in the hand: recenter on this at release
    if dp > 0.004 or da > 4.0:
        measured = Grasp(object_id=oid, T_obj_tcp=T_meas, width=grasp.width,
                         approach_dir_obj=T_meas[:3, 2].copy(), name=grasp.name)
        pinch = float(res.gripper_cmds[k - 1])
        found = plan_ladder(env, measured, goal, budget, log, planner,
                            lambda T_g, z, seed: plan_place(env, measured, Placement(oid, T_g, slot=goal.slot),
                                                            seed=seed, planner=planner, opening=pinch, place_z=z),
                            event="replan")
        replanned = None
        if found is not None:
            replanned, T_goal = found
        log.add(event="in_hand", object=oid, grasp=grasp.name, ok=replanned is not None,
                shift_mm=round(dp * 1000, 1), turn_deg=round(da, 1),
                reason="" if replanned is not None else "re-plan with measured grasp failed")
        if replanned is None:
            put_back(env, measured, T_pick, budget, log)
            return "slipped_put_back"
        rest = (replanned.joint_traj, replanned.gripper_cmds)
    if execute_place(env, rest[0], rest[1], oid, grasp.width, stats, log, grasp.name,
                     T_obj_tcp=in_hand) == "dropped":
        return "grasp_failed"
    env.settle(200)
    ok, supports = seated(env, oid)
    pos = env.get_object_pose(oid)[0]
    err = float(np.linalg.norm(pos[:2] - T_goal[:2, 3]))
    upright = tilt_deg(env, oid) < MAX_PLACED_TILT_DEG
    ok = ok and upright
    log.add(event="place", object=oid, grasp=grasp.name, ok=ok and err < 0.03, supports=supports,
            goal_err_mm=round(err * 1000, 1), forbidden=stats.get("forbidden", 0),
            open_touch=stats.get("open_touch", 0), tilt=round(tilt_deg(env, oid), 1),
            forbidden_kinds=stats.get("forbidden_kinds", {}))
    if ok and err < 0.03:
        return "placed"
    back_off(env, oid, grasp.width)
    env.settle(100)
    return "not_seated"


def place_object(env, goal: Goal, grasp_source: Callable, budget: Budget, log: Log,
                 planner: str = "rrt") -> dict:
    """All fallbacks for one object. ``grasp_source(env, object_id, round, exclude)`` -> grasps."""
    oid = goal.object_id
    failed: List[np.ndarray] = []
    tried = 0
    budget.start_object()
    for rnd in range(budget.lndf_rounds):
        t0 = time.perf_counter()
        grasps = grasp_source(env, oid, rnd, failed)
        log.add(event="grasps", object=oid, ok=bool(grasps), round=rnd, n=len(grasps),
                names=[g.name for g in grasps], predict_s=round(time.perf_counter() - t0, 1))
        for grasp in grasps:
            if not budget.can_execute() or not budget.can_plan():
                return {"object": oid, "ok": False, "reason": "budget exhausted", "grasps_tried": tried}
            T_obj = env.T_world_obj(oid)
            if T_obj[2, 2] < 0.5:
                # Toppled: grasps from this round were filtered at the upright pose.
                log.add(event="observe", object=oid, ok=False, reason="object tipped over; new LNDF round")
                break
            tried += 1
            outcome = attempt(env, grasp, goal, budget, log, planner)
            if outcome == "placed":
                return {"object": oid, "ok": True, "grasp": grasp.name, "grasps_tried": tried, "round": rnd}
            if outcome == "open_loop_failed":
                return {"object": oid, "ok": False, "grasp": grasp.name, "grasps_tried": tried,
                        "reason": "open-loop execution failed (no recovery in this mode)"}
            if outcome in ("grasp_failed", "slipped_put_back", "not_seated"):
                failed.append(grasp.T_obj_tcp)
            if outcome == "not_seated" and "rack" in env.object_supports(oid):
                # It is in the rack but not stable: grasp it again from there.
                log.add(event="observe", object=oid, ok=False, reason="in the rack but not seated; re-grasping")
            # Grasps are in the object frame and every attempt re-reads the object pose, so the
            # remaining candidates stay valid after the object was nudged. A new LNDF round
            # (new seed, on the current cloud, failed grasps excluded) starts when they run out
            # or the object tipped over.
    return {"object": oid, "ok": False, "reason": "all grasps and LNDF rounds failed", "grasps_tried": tried}


def run_fixed_goals(env, goals: List[Goal], grasp_source: Callable, budget: Optional[Budget] = None,
                    planner: str = "rrt") -> dict:
    """Place every object at its fixed goal; failed objects get one more pass at the end."""
    budget = budget or Budget()
    log = Log()
    t0 = time.perf_counter()
    results = {}
    queue = list(goals)
    stuck = None
    for pass_no in range(2):
        retry = []
        for goal in queue:
            try:
                res = place_object(env, goal, grasp_source, budget, log, planner)
            except StuckOnGripper as e:
                stuck = str(e)
                results[goal.object_id] = {"object": goal.object_id, "ok": False, "pass": pass_no,
                                           "reason": f"episode ended: {stuck} stuck on the gripper"}
                break
            res["pass"] = pass_no
            results[goal.object_id] = res
            if not res["ok"]:
                retry.append(goal)
        queue = retry
        if stuck or not queue or not budget.closed_loop or budget.used_exec >= budget.executions \
                or budget.used_plans >= budget.plans:
            break
    final = {}
    for goal in goals:
        ok, supports = seated(env, goal.object_id)
        err = float(np.linalg.norm(env.get_object_pose(goal.object_id)[0][:2] - goal.T_world_obj[:2, 3]))
        tilt = tilt_deg(env, goal.object_id)
        final[goal.object_id] = {"seated": ok and tilt < MAX_PLACED_TILT_DEG, "goal_err_mm": round(err * 1000, 1),
                                 "tilt_deg": round(tilt, 1), "supports": supports}
    success = all(v["seated"] and v["goal_err_mm"] < 30 for v in final.values())
    return {"success": success, "objects": results, "final": final, "log": log.rows, "stuck": stuck,
            "plans": budget.used_plans, "executions": budget.used_exec,
            "seconds": round(time.perf_counter() - t0, 1)}
