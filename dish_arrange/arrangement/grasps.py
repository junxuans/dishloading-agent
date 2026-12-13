"""Grasp families for the face-down rack policy and the release pre-check.

A grasp is rigid: the hand pose at release is ``T_world_target @ T_obj_tcp``, so the family of
each policy mode is chosen by where that puts the hand (measured on the model: hand body
20 cm along the closing axis, 6.3 cm thick, palm 3.7 cm behind the TCP, pads 1.7 cm):

* ``inverted`` (mugs, 180° about rack x, handle toward the robot): LNDF **handle** grasp
  (Kirill's manual demos), plus a *levelled* copy rotated about the closing axis so the
  approach is horizontal: a flip about a horizontal axis then keeps the hand level. The TCP
  must sit >= ``MIN_HANDLE_H`` up the handle (wrist above the table at pickup) and
  >= ``MIN_ABOVE_GRASP`` below the rim (fingers above the base wires when inverted; Kirill's
  demos pinch the handle near its top, 2-3 cm below the rim, with the approach pitched ~50° down).
* ``lean`` (bowls, plates; rotated about rack x against a tine row): **top rim pinch**, closing
  across the wall. Which rim point and how the approach is tilted decides whether the hand
  is clear of the neighbouring tine row after the roll:
  - plate (100°): pinch at the rim point that ends up on *top* of the standing plate (object
    +y for side +1), vertical approach; the roll about the tangent turns the hand's long axis
    vertical, ~22 cm above the table, and the approach ends 10° above horizontal.
  - bowl (130°): pinch on the object ±x side (closing along the roll axis) with the approach
    tilted ``BOWL_TILT_DEG`` toward the opening side; after the roll the approach points 10°
    below horizontal. The hand still crosses the far tine row near tine height when the bowl
    rests on the base, so the bowl is released ``RELEASE_LIFT`` higher (lowest point at the
    tine tops) and dropped; see ``release_offset``. A horizontal rim approach is impossible for
    a wide bowl: the 6.3 cm thick hand would sit over the rim arc.
  A rolled top pinch of a bowl without the tilt points the approach 40° up at 130° and is
  rejected by ``Grasp.feasible_at``.

* ``lean_y`` (bowls, v3; about rack y, opening toward the open front, bottom on the far rim bar):
  ``lean_y_family``, a rim pinch at the wall flat 64° around the rim from the front-top point toward
  either tine row, approach tilted 30-50° (40° ranks first) along the tangent. After the roll the closing axis is mostly
  vertical, the approach about horizontal toward +x, and the hand stands in front of the bowl inside its
  own cell, 3-5 cm above the base wires, its 6.3 cm thickness across the cell (geometric sweep 2026-11-20:
  the front-top pinch itself puts the hand body into the base; full inversion has no rim pinch at all,
  the best leaves the hand 20 cm below the base wires). The bowl leans back on the bar, so it moves away
  from the fingers (along the approach) if it moves at all.
* ``lean`` plates, mode set ``v3_side`` (measured 0/3, not the default): ``side_pinch_family``, the rim at the rack +-x end of the plate, closing along the
  roll axis, approach tilted 40-50° along the tangent: after a 105° roll the approach points 30-35° down
  toward the row the plate rests against and the hand is above the tine tops (9 cm above the base).

Ranking (deterministic): IK from ``HOME_Q`` at pickup and at release, forbidden contacts at the
release pose (object teleported to the target, open hand), posture cost. ``release_check`` is
the same test on one grasp, for the arrangement search.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..contracts import GRIPPER_OPEN, HOME_Q, Grasp, approach_not_up
from ..grasp.scripted import PAD_HALF, side_grasps
from ..planning.pick_place import LIMIT_MARGIN, ik_to_tcp
from . import policy

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "out" / "grasp_cache"

MIN_HANDLE_H = 0.08          # TCP height on the handle at pickup (horizontal approach: wrist clears the table)
MIN_ABOVE_GRASP = 0.012      # H - h at an inverted release: fingers (1.05 cm half-width) above the base wires.
                             # The hand body itself hangs outside the rack's open front when the handle
                             # points at the robot; the contact check at release verifies that.
BOWL_TILT_DEG = 32.0         # pickup approach tilt of the bowl pinch (<= 32°: palm above the rim; >= 29°: approach not up at 130°)
RELEASE_LIFT = {"bowl": 0.11, "plate": 0.01}   # release this far above the resting pose and let the object drop:
                             # bowl: lowest point at the tine tops (the hand is otherwise in the far tine row);
                             # plate: at the policy's 100° only drops <= 3 cm still slide to ~148° (planned at
                             # >= 105° any drop up to 8 cm does, which would allow 0.06 and more hand clearance
                             # over the far tine row). Measured with policy.settle_in_place.
MAX_UP = {"bowl": 0.7, "plate": 0.55}  # approach_not_up limit per kind (plate 0.55: rim-top pinch at a 120 deg lean, 30 deg up); a dropped object's hand is above the
                             # tines by construction, so its approach may point up (bowl 45°, plate 110° lean:
                             # 20°); the contact check is the judge.
HIT_TOL = 1e-3


# ----------------------------------------------------------------------------- helpers
def _frame(point, y_axis, z_axis) -> np.ndarray:
    y = np.asarray(y_axis, float) / np.linalg.norm(y_axis)
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, z), y, z], 1)
    T[:3, 3] = point
    return T


def _rot_y(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    R = np.eye(4)
    R[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return R


# The v3 families release close to the resting pose: the lean_y bowl's hand is in its own cell and the
# side-pinched plate's hand is above the tine tops, so neither needs the v2 drop.
RELEASE_LIFT_FAMILY = {"lean_y": 0.01, "side_pinch": 0.01}


def release_offset(asset) -> float:
    """Extra release height for this object (``plan_pick_place(place_z=...)``), by grasp family / kind."""
    mode = policy.target_mode(asset)
    if mode.leaning:
        fam = family_for(asset, mode)
        if fam in RELEASE_LIFT_FAMILY:
            return RELEASE_LIFT_FAMILY[fam]
    return RELEASE_LIFT.get(asset.kind, 0.01)


def level_grasp(grasp: Grasp) -> Grasp:
    """Rotate ``T_obj_tcp`` about the TCP closing axis (tcp y) until the approach (tcp z) is
    horizontal in the object frame. The pinch contact (a vertical bar between the pads) is
    unchanged; only the hand's pitch is."""
    R = grasp.T_obj_tcp[:3, :3]
    x3, z3 = R[2, 0], R[2, 2]                 # object-z components of tcp x and tcp z
    if abs(z3) < 1e-6:
        return grasp
    phi = np.arctan2(-z3, x3)                 # z' = cos(phi) z + sin(phi) x has zero object-z component
    if phi > np.pi / 2:
        phi -= np.pi
    elif phi < -np.pi / 2:
        phi += np.pi
    T = grasp.T_obj_tcp @ _rot_y(phi)
    return Grasp(object_id=grasp.object_id, T_obj_tcp=T, width=grasp.width,
                 approach_dir_obj=T[:3, 2].copy(), score=grasp.score, name=grasp.name + "_lvl")


# ----------------------------------------------------------------------------- mug: LNDF handle grasps
def _mug_cache_key(env, oid: str) -> Optional[str]:
    spec = next((o for o in env.cfg.objects if o.object_id == oid), None)
    if spec is None or spec.kind != "ndf_mug":
        return None
    return f"manual_{spec.mug_id}_s{spec.scale:g}"


def lndf_handle_grasps(env, oid: str, n: int = 8) -> List[Grasp]:
    """Kirill's manual-demo LNDF (~40 s per call), cached per mug id under ``out/grasp_cache``."""
    key = _mug_cache_key(env, oid)
    path = CACHE_DIR / f"{key}.npz" if key else None
    if path is not None and path.exists():
        d = np.load(path, allow_pickle=False)
        return [Grasp(object_id=oid, T_obj_tcp=T, width=float(w), approach_dir_obj=T[:3, 2].copy(),
                      score=float(s), name=str(nm))
                for T, w, s, nm in zip(d["T_obj_tcp"], d["width"], d["score"], d["name"])]
    from ..grasp import propose_grasps
    grasps = propose_grasps(env, oid, n=n, method="manual")
    if path is not None and grasps:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, T_obj_tcp=np.stack([g.T_obj_tcp for g in grasps]),
                 width=np.array([g.width for g in grasps]), score=np.array([g.score for g in grasps]),
                 name=np.array([g.name for g in grasps]))
    return grasps


def scripted_handle_grasps(asset, oid: str, heights=(0.085, 0.10, 0.115)) -> List[Grasp]:
    """Fallback without LNDF: pinch the handle bar from the sides, approach horizontal toward
    the body. The bar is located from the surface samples beyond the body radius."""
    P = asset.surface_points
    di = asset.meta.get("decomposer_info") or {}
    r = float(di.get("rim_outer_radius", asset.extents[0] / 2))
    az = np.radians(float(di.get("handle_dir_deg", 90.0)))
    u = np.array([np.cos(az), np.sin(az), 0.0])                     # handle direction
    out = []
    for h in heights:
        sl = P[np.abs(P[:, 2] - h) < 0.006]
        along = sl @ u
        bar = sl[along > along.max() - 0.014] if len(sl) else sl    # outermost 14 mm: the bar's cross-section
        if len(bar) < 5 or along.max() < r + 0.015:
            continue
        c = bar.mean(0)
        c[2] = h
        for roll, sign in (("a", 1.0), ("b", -1.0)):
            T = _frame(c, sign * np.cross([0, 0, 1.0], u), -u)        # closing tangential, approach toward the body
            out.append(Grasp(object_id=oid, T_obj_tcp=T, width=GRIPPER_OPEN, approach_dir_obj=T[:3, 2].copy(),
                             score=0.5 - 2.0 * h, name=f"handle_h{h * 100:.0f}{roll}"))
    return out


def handle_family(env, oid: str, use_lndf: bool = True) -> List[Grasp]:
    asset = env.assets[oid]
    H = float(asset.height)
    base = lndf_handle_grasps(env, oid) if (use_lndf and asset.kind == "ndf_mug") else []
    if asset.kind == "ndf_mug":
        # Scripted pinches lower on the handle: more IK branches for the pickup, and the LNDF demos
        # all sit near the handle's top bend where the mug rotated 13° in hand during the flip
        # (0.5° for the low pinch), so the height preference below ranks these first.
        base += scripted_handle_grasps(asset, oid)
    else:
        base = base or side_grasps(asset, oid)
    out = []
    for g in base:
        h = float(g.T_obj_tcp[2, 3])
        # Lower grasps leave more hand clearance at the inverted release; too low and the wrist
        # hits the table at pickup.
        if h < MIN_HANDLE_H or H - h < MIN_ABOVE_GRASP:
            continue
        g.score -= 2.0 * h
        if abs(g.T_obj_tcp[2, 2]) <= 0.05:
            out.append(g)
            continue
        lvl = level_grasp(g)
        out.append(lvl)
        # Pitched 10° down: still within approach_not_up after the flip (z = 0.17), a different
        # wrist posture for the pickup.
        tilted = Grasp(object_id=oid, T_obj_tcp=lvl.T_obj_tcp @ _rot_y(np.radians(10.0)), width=g.width,
                       score=g.score - 0.05, name=g.name + "_p10")
        tilted.approach_dir_obj = tilted.T_obj_tcp[:3, 2].copy()
        if tilted.T_obj_tcp[2, 2] < 0:
            out.append(tilted)
    return out


# ----------------------------------------------------------------------------- bowl / plate: rim pinches
def rim_pinch(asset, oid: str, azimuth_deg: float, depth: float, tilt_deg: float = 0.0,
              tilt_sign: float = 1.0, name: str = "") -> Grasp:
    """Pinch of the rim wall at ``azimuth_deg``, TCP ``depth`` below the rim, closing radially.
    ``tilt_deg`` pitches the approach within the wall's tangent plane (pads stay parallel to the
    wall) toward ``tilt_sign * tangent``; the hand body moves the other way."""
    r, wall = float(asset.meta["radius"]), float(asset.meta.get("wall", 0.005))
    H = float(asset.height)
    a = np.radians(azimuth_deg)
    radial = np.array([np.cos(a), np.sin(a), 0.0])
    tangent = np.array([-np.sin(a), np.cos(a), 0.0])
    b = np.radians(tilt_deg)
    approach = -np.cos(b) * np.array([0, 0, 1.0]) + np.sin(b) * tilt_sign * tangent
    point = (r - wall / 2) * radial + np.array([0, 0, H - depth])
    T = _frame(point, radial, approach)
    return Grasp(object_id=oid, T_obj_tcp=T, width=GRIPPER_OPEN, approach_dir_obj=approach.copy(), name=name)


def lean_family(env, oid: str, mode: policy.Mode) -> List[Grasp]:
    asset = env.assets[oid]
    H = float(asset.height)
    s = 1.0 if mode.side > 0 else -1.0
    out = []
    # (a) rim point that ends on top after the roll (object +y for side +1), vertical approach:
    # roll about the tangent, hand long axis ends vertical. Preferred: a thin-wall pinch cannot
    # transmit much torque (measured 13-18° in-hand rotation under gravity), and from this point
    # the dish hangs close to its planned tilt anyway (COM below the pinch: plate ~94°, bowl ~118°).
    top_az = 90.0 * s
    for depth in (0.008, 0.012):
        for dyaw in (0.0, 15.0, -15.0):
            g = rim_pinch(asset, oid, top_az + dyaw, min(depth, H - 0.01), name=f"rimtop_d{depth * 1000:.0f}_y{dyaw:+.0f}")
            g.score = 0.5 - 0.01 * abs(dyaw)
            out.append(g)
    # (b) object +-x side (closing along the roll axis), approach tilted toward the opening side
    # (-side*y) so that after the roll it points slightly down. Fallback: the roll axis is the
    # pinch's hinge axis, and the dish hangs 8-10 cm off the pinch, so it rotates back in hand.
    for az in (0.0, 180.0):
        tangent_sign = -s * (1.0 if az == 0.0 else -1.0)    # tangent at az=0 is +y, at az=180 is -y
        for tilt in (0.0, BOWL_TILT_DEG):
            for depth in (0.010, 0.014):
                out.append(rim_pinch(asset, oid, az, min(depth, H - 0.01), tilt_deg=tilt, tilt_sign=tangent_sign,
                                     name=f"rimside_az{az:.0f}_t{tilt:.0f}_d{depth * 1000:.0f}"))
    return out


def lean_y_family(env, oid: str, mode: policy.Mode) -> List[Grasp]:
    """Rim pinches for ``lean_y`` (see the module docstring). Azimuths are wall-segment centres (pads on a
    flat) on either side of the front-top point; the object frame is the policy's (``flat_yaw_deg``)."""
    asset = env.assets[oid]
    H = float(asset.height)
    yaw = policy.flat_yaw_deg(asset)
    n = asset.body_geoms_xml.count('type="box"') or 14
    step = 360.0 / n
    out = []
    # front-top point in the object frame is az = -yaw; candidates ~50-65 deg from it toward +-y
    for sign in (+1.0, -1.0):
        az = -yaw + sign * 64.0
        az = step * round(az / step)                    # nearest flat
        for tilt in (40.0, 50.0, 30.0):
            for depth in (0.008, 0.012):
                g = rim_pinch(asset, oid, az, min(depth, H - 0.01), tilt_deg=tilt, tilt_sign=sign,
                              name=f"rimfront_az{az:.0f}_t{tilt:.0f}_d{depth * 1000:.0f}")
                g.score = 0.5 - 0.005 * abs(tilt - 40.0) - 2.0 * depth
                out.append(g)
    return out


def side_pinch_family(env, oid: str, mode: policy.Mode) -> List[Grasp]:
    """Plate (``lean`` about rack x): rim pinch at the object +-x end (closing along the roll axis) with the
    approach tilted 40-50° along the tangent, toward the side that ends pointing down after the roll."""
    asset = env.assets[oid]
    H = float(asset.height)
    s = 1.0 if mode.side > 0 else -1.0
    out = []
    for az in (0.0, 15.0, -15.0, 180.0, 165.0, -165.0):
        base = 0.0 if abs(az) < 90 else 180.0
        tangent_sign = -s * (1.0 if base == 0.0 else -1.0)
        for tilt in (50.0, 40.0):
            for depth in (0.010, 0.014):
                g = rim_pinch(asset, oid, az, min(depth, H - 0.01), tilt_deg=tilt, tilt_sign=tangent_sign,
                              name=f"rimend_az{az:.0f}_t{tilt:.0f}_d{depth * 1000:.0f}")   # not "side*": the planner reads that as a body grasp
                g.score = 0.5 - 0.005 * abs(az - base if base == 0.0 else abs(az) - 180.0) - 0.002 * (50.0 - tilt)
                out.append(g)
    return out


# per policy mode set (policy.MODE_SETS) and (kind, mode): the family ``candidate_grasps`` uses for a
# leaning mode; anything not listed uses ``lean_family`` for "lean" and ``lean_y_family`` for "lean_y".
FAMILY_SETS = {"v2": {}, "v3": {}, "v3_side": {("plate", "lean"): "side_pinch"}}
FAMILIES = {"lean": lean_family, "side_pinch": side_pinch_family, "lean_y": lean_y_family}


def family_for(asset, mode: policy.Mode) -> str:
    chosen = FAMILY_SETS.get(policy.ACTIVE.get("name"), {}).get((asset.kind, mode.name))
    return chosen or ("lean_y" if mode.name == "lean_y" else "lean")


# ----------------------------------------------------------------------------- ranking / pre-check
def _release_pose(env, object_id: str, T_world_target: np.ndarray, place_z: Optional[float] = None) -> np.ndarray:
    """Object pose at the moment of release: the planner's ``T_down`` (target + ``place_z``)."""
    T = T_world_target.copy()
    T[2, 3] += release_offset(env.assets[object_id]) if place_z is None else place_z
    return T


def _ik_and_hits(env, grasp: Grasp, T_world_obj: np.ndarray, carrying: bool, seed: int = 0):
    """(q or None, posture cost, forbidden-contact pairs) for the TCP at ``T_world_obj @ T_obj_tcp``.
    Carrying: the object is teleported along with the hand and counts as held. Restores ``env``."""
    oid = grasp.object_id
    T = grasp.tcp_in_world(T_world_obj)
    width = float(np.clip(grasp.width or GRIPPER_OPEN, 0.005, GRIPPER_OPEN))
    state = env.get_state()
    try:
        q, ok, _, _ = ik_to_tcp(env, T, HOME_Q, gripper=width, held_object=oid if carrying else None,
                                T_obj_tcp=grasp.T_obj_tcp if carrying else None, seed=seed, retries=3,
                                margin=0.0)
        if not ok:
            return None, 0.0, set()
        lo, hi = env.model.jnt_range[:7].T
        hits = set()
        if np.any(q - lo < LIMIT_MARGIN) or np.any(hi - q < LIMIT_MARGIN):
            hits.add(("joint", "limit"))
        env.set_arm_q(q)
        env.set_gripper(width)
        if carrying:
            env.set_object_T(oid, T_world_obj)
        for c in env.forbidden_contacts(oid if carrying else None):
            if c["dist"] <= HIT_TOL:
                hits.add(tuple(sorted((c["body1"], c["body2"]))))
        if carrying:
            # Release hygiene: forbidden_contacts exempts the palm on the held object, but a palm
            # pressing the rim while the fingers open rotates a leaning dish back (measured 124 -> 79 deg).
            env.set_gripper(GRIPPER_OPEN)
            from .planner_tweaks import HAND_CLEAR, hand_clearance
            if hand_clearance(env, oid) < HAND_CLEAR:
                hits.add(("hand", oid))
        return q, 0.05 * float(np.linalg.norm(q - HOME_Q)), hits
    finally:
        env.set_state(state)


def release_check(env, grasp: Grasp, T_world_target: np.ndarray, place_z: Optional[float] = None) -> Tuple[bool, str]:
    """Cheap pre-check of a grasp at a target pose: approach not up, IK with joint-limit margin,
    no forbidden contacts at the release pose (object at the target, hand open), hand body
    >= ``planner_tweaks.HAND_CLEAR`` from the object."""
    T_rel = _release_pose(env, grasp.object_id, T_world_target, place_z)
    if not approach_not_up(grasp.tcp_in_world(T_rel), MAX_UP.get(env.assets[grasp.object_id].kind, 0.2)):
        return False, "approach_up"
    q, _, hits = _ik_and_hits(env, grasp, T_rel, carrying=True)
    if q is None:
        return False, "ik_failed"
    if ("joint", "limit") in hits:
        return False, "joint_limit"
    if hits:
        return False, "collision:" + ",".join("-".join(h) for h in sorted(hits))
    return True, "ok"


def candidate_grasps(env, object_id: str, T_world_target: np.ndarray, n: int = 6,
                     use_lndf: bool = True, place_z: Optional[float] = None) -> List[Grasp]:
    """Ranked grasps of ``object_id`` for the policy mode of its kind, executable at
    ``T_world_target``: feasible approach after the roll, clearance rules of the family, then
    IK reachability at pickup and release and forbidden contacts at release. Grasps whose pickup
    or release IK fails are dropped (the task planner never sees them); ``place_z`` is the release
    height the planner will be given (default ``release_offset``)."""
    asset = env.assets[object_id]
    mode = policy.target_mode(asset)
    if mode.name == "inverted":
        fam = handle_family(env, object_id, use_lndf=use_lndf)
    elif mode.leaning:
        fam = FAMILIES[family_for(asset, mode)](env, object_id, mode)
    else:
        from ..grasp.scripted import scripted_grasps
        fam = scripted_grasps(asset, object_id, n=20)
    T_rel = _release_pose(env, object_id, T_world_target, place_z)
    T_pick = env.T_world_obj(object_id)
    ranked = []
    max_up = MAX_UP.get(asset.kind, 0.2)
    for i, g in enumerate(fam):
        if not g.feasible_at(T_rel, max_up):
            continue
        cost = -g.score
        q_pick, c_pick, hits_pick = _ik_and_hits(env, g, T_pick, carrying=False)
        if q_pick is None:
            continue
        cost += c_pick + 3.0 * len(hits_pick)
        q_rel, c_rel, hits_rel = _ik_and_hits(env, g, T_rel, carrying=True)
        if q_rel is None:
            continue
        cost += c_rel + 3.0 * len(hits_rel)
        ranked.append((cost, i, g))
    ranked.sort(key=lambda t: (t[0], t[1]))
    out = []
    for cost, _, g in ranked[:n]:
        g.score = -cost
        out.append(g)
    return out
