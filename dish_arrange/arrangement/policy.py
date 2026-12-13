"""Orientation policy and rack-frame pose constructors for the five-dish benchmark.

Every concave object goes in **face down**:

* ``inverted`` (mugs): 180° about x, handle toward the rack's -x side (the open front, where the robot is).
* ``lean`` (bowls, plates): rotated ``tilt_deg`` about the rack x axis so the opening points down and
  sideways; the object rests on its lowest point on the base wires and against the tine row on ``side``
  (+1 = the row at larger y). Bowls: 130° (settle at 150-158° on 8 cm tines). Plates: planned at 110°
  (a rim-top pinch rolled about the tangent hangs the plate at ~95° in hand; released there it tips to
  ~145-180° against the row; 100° was on the edge and fell back to 90°, agent B 2026-11-20).
* ``lean_y`` (bowls, 2026-11-20 v3): rotated ``tilt_deg`` about the rack **y** axis, opening toward the open
  front (-x, the robot) and down, the bottom leaning back on the far (+x) rim bar; rack x is pinned by the
  far wall (``x`` is ignored), y defaults to the cell centre (the 16 cm bowl leaves 2.5 mm per side in the
  16.5 cm gap between tine rows, only with a flat of its 14-gon wall facing each row, ``flat_yaw_deg``; the
  scene scorer pins both x and y). ``settle_in_place`` (5 cm rim): 120° -> 119.8°; 125° falls forward to a
  flat 180° (still face down); 115° -> 108°, 110° -> 101°, <= 105° slides back to 90° (sideways). Through
  the planner (``scripts/test_flip_grasps.py --variant v3``) 9/9 seeds at planned 115/120/123°, final
  111-123°. The released hand is in front of the bowl, between it and the open front, inside the bowl's
  own cell (see ``grasps.lean_y_family``).

``MODE_SETS`` keeps every measured policy; ``use_modes(name)`` switches ``MODES`` in place.

Poses are built in the rack frame from the object's rim radius / height and returned in the world frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..contracts import euler_xyz_to_quat, mat_to_quat, pose_to_mat, quat_mul, quat_to_mat
from ..rack import RackConfig, slot_centers_rack

LEAN_MODES = ("lean", "lean_y")

MODE_SETS: Dict[str, Dict[str, Tuple[str, float]]] = {   # kind -> (mode, planned tilt in degrees)
    # baseline upright-tine lean geometry (superseded by far-bar lean_y for bowls):
    "v2": {"ndf_mug": ("inverted", 180.0), "simple_cup": ("inverted", 180.0),
           "bowl": ("lean", 130.0), "plate": ("lean", 110.0)},
    # v3 (2026-11-20 day): bowls lean back on the far rim bar (about rack y, grasps.lean_y_family): 9/9 seeds
    # face down through the planner at 115-123°. Plates unchanged from v2 (no face-down family found).
    "v3": {"ndf_mug": ("inverted", 180.0), "simple_cup": ("inverted", 180.0),
           "bowl": ("lean_y", 120.0), "plate": ("lean", 110.0)},
    # v3 + plates side-pinched at the rim end (grasps.side_pinch_family), planned at 105°: measured 0/3
    # (held at ~102°, tips forward onto the inner finger); kept for the record and further work.
    "v3_side": {"ndf_mug": ("inverted", 180.0), "simple_cup": ("inverted", 180.0),
                "bowl": ("lean_y", 120.0), "plate": ("lean", 105.0)},
}
MODES: Dict[str, Tuple[str, float]] = dict(MODE_SETS["v3"])     # kind -> (mode, planned tilt, degrees)
ACTIVE = {"name": "v3"}


def use_modes(name: str) -> None:
    """Switch the policy (``MODE_SETS[name]``) in place for every module that reads ``MODES``."""
    MODES.clear()
    MODES.update(MODE_SETS[name])
    ACTIVE["name"] = name


@dataclass(frozen=True)
class Mode:
    name: str            # "inverted" | "lean" | "lean_y" | "upright"
    tilt_deg: float      # planned tilt (about rack x for lean, about rack y for lean_y)
    side: int = +1       # lean: which tine row the object rests against (+1: larger y)

    @property
    def leaning(self) -> bool:
        return self.name in LEAN_MODES


def target_mode(asset, side: int = +1) -> Mode:
    name, tilt = MODES.get(asset.kind, ("upright", 0.0))
    return Mode(name, tilt, side)


def rim_geometry(asset) -> Tuple[float, float]:
    """(rim radius, height) of a cup/bowl/plate/mug from its asset."""
    di = asset.meta.get("decomposer_info") or {}
    if "rim_outer_radius" in di:
        return float(di["rim_outer_radius"]), float(asset.height)
    return float(asset.extents[0]) / 2.0, float(asset.height)


def cell_bounds(cfg: RackConfig, cell: int) -> Tuple[float, float, float, float]:
    """Interior (xmin, xmax, ymin, ymax) of ``cell`` in the rack frame, between its tine rows."""
    L, r = cfg.length, cfg.wire_radius
    y0 = -L / 2 + r + cell * cfg.slot_spacing
    return (-cfg.slot_width / 2 + r, cfg.slot_width / 2 - r, y0 + r, y0 + cfg.slot_spacing - r)


def row_y(cfg: RackConfig, cell: int, side: int) -> float:
    """y of the tine row bounding ``cell`` on ``side`` (rack frame)."""
    L = cfg.length
    return -L / 2 + cfg.wire_radius + (cell + (1 if side > 0 else 0)) * cfg.slot_spacing


def _ring_points(r: float, H: float, n: int = 64) -> np.ndarray:
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(phi), r * np.sin(phi), np.zeros_like(phi)], 1)
    return np.concatenate([ring, ring + [0.0, 0.0, H]])


def lean_pose_rack(cfg: RackConfig, cell: int, r: float, H: float, tilt_deg: float, side: int = +1,
                   x: float = 0.0, gap: float = 0.004) -> np.ndarray:
    """Object (rim radius r, height H, origin at its bottom centre) rotated ``tilt_deg`` about rack x,
    its outline ``gap`` from the tine row on ``side`` and ``gap`` above the base wires. Rack frame 4x4."""
    th = side * np.radians(tilt_deg)
    q = euler_xyz_to_quat(th, 0.0, 0.0)
    P = _ring_points(r, H) @ quat_to_mat(q).T
    y_edge = P[:, 1].max() if side > 0 else P[:, 1].min()
    y = row_y(cfg, cell, side) - side * (cfg.wire_radius + gap) - y_edge
    z = cfg.base_height + cfg.wire_radius + gap - P[:, 2].min()
    return pose_to_mat(np.array([x, y, z]), q)


def flat_yaw_deg(asset) -> float:
    """Yaw about the object axis that turns a flat of a box-segment wall (``assets.make_simple_cup``:
    segment centres at k * 360/n) toward object +y, so the wall's width along rack y is the across-flats
    diameter (16.0 cm for the bowl, vs 16.46 cm across corners). 0 for meshes."""
    n = asset.body_geoms_xml.count('type="box"') if getattr(asset, "body_geoms_xml", "") else 0
    if n < 3:
        return 0.0
    step = 360.0 / n
    return float(90.0 - step * round(90.0 / step))


def lean_y_pose_rack(cfg: RackConfig, cell: int, r: float, H: float, tilt_deg: float, y: Optional[float] = None,
                     yaw_deg: float = 0.0, gap: float = 0.004) -> np.ndarray:
    """Object (rim radius r, height H, origin at its bottom centre) rotated ``tilt_deg`` about rack y with the
    opening toward -x (the open front), ``gap`` above the base wires and ``gap`` (plus the wire radius) from the
    far rim bar (+x, ``rim_height`` above the base), which its bottom leans on. ``yaw_deg`` turns the object
    about its own axis first. Rack frame 4x4; x is set by the wall, y defaults to the cell centre."""
    th = np.radians(tilt_deg)
    c, s_ = np.cos(-th), np.sin(-th)
    Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    q = quat_mul(mat_to_quat(Ry), euler_xyz_to_quat(0.0, 0.0, np.radians(yaw_deg)))
    R = quat_to_mat(q)
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.stack([r * np.cos(phi), r * np.sin(phi), np.zeros_like(phi)], 1)
    P = np.concatenate([ring + [0.0, 0.0, h] for h in np.linspace(0.0, H, 10)]) @ R.T
    z = cfg.base_height + cfg.wire_radius + gap - P[:, 2].min()
    zt, xb = cfg.base_height + cfg.rim_height, cfg.slot_width / 2
    lo, hi = -cfg.slot_width / 2, xb
    for _ in range(40):                     # largest x whose outline keeps wire_radius + gap from the far bar
        x = (lo + hi) / 2
        blocked = np.any((P[:, 0] + x > xb) & (P[:, 2] + z < zt)) or \
            np.min(np.hypot(P[:, 0] + x - xb, P[:, 2] + z - zt)) < cfg.wire_radius + gap
        lo, hi = (lo, x) if blocked else (x, hi)
    yc = slot_centers_rack(cfg)[cell][1] if y is None else y
    return pose_to_mat(np.array([lo, yc, z]), q)


def inverted_pose_rack(cfg: RackConfig, cell: int, H: float, handle_dir_deg: Optional[float],
                       x: float = 0.0, y: Optional[float] = None, gap: float = 0.004) -> np.ndarray:
    """Object upside down (origin at the top after the flip), handle pointing along rack -x."""
    c = slot_centers_rack(cfg)[cell]
    yaw = 0.0 if handle_dir_deg is None else -np.pi - np.radians(handle_dir_deg)   # R_x(pi) R_z(yaw): a -> -(a+yaw) = pi
    q = euler_xyz_to_quat(np.pi, 0.0, 0.0)
    q = quat_mul(q, euler_xyz_to_quat(0.0, 0.0, yaw))
    p = np.array([x, c[1] if y is None else y, cfg.base_height + cfg.wire_radius + gap + H])
    return pose_to_mat(p, q)


def rack_pose(env, object_id: str, cell: int, x: float = 0.0, side: int = +1,
              tilt_deg: Optional[float] = None, y: Optional[float] = None) -> np.ndarray:
    """World pose of ``object_id`` placed in ``cell`` of the rack per its mode, at rack-x offset ``x``
    (``lean_y``: x is set by the far wall and ignored; ``y`` is the free coordinate, default the cell centre)."""
    cfg = env.cfg.rack
    asset = env.assets[object_id]
    mode = target_mode(asset, side)
    tilt = mode.tilt_deg if tilt_deg is None else tilt_deg
    r, H = rim_geometry(asset)
    if mode.name == "inverted":
        di = asset.meta.get("decomposer_info") or {}
        hd = di.get("handle_dir_deg")
        T_ro = inverted_pose_rack(cfg, cell, H, None if hd is None else float(hd), x=x, y=y)
    elif mode.name == "lean":
        T_ro = lean_pose_rack(cfg, cell, r, H, tilt, side=side, x=x)
    elif mode.name == "lean_y":
        T_ro = lean_y_pose_rack(cfg, cell, r, H, tilt, y=y, yaw_deg=flat_yaw_deg(asset))
    else:
        c = slot_centers_rack(cfg)[cell]
        T_ro = pose_to_mat(np.array([x, c[1] if y is None else y, c[2] + 0.004]), euler_xyz_to_quat(0, 0, 0))
    return cfg.T_world_rack() @ T_ro


def facing(env, object_id: str) -> dict:
    """Tilt of the object's z axis from world up, and where its opening points."""
    z = env.T_world_obj(object_id)[:3, 2]
    tilt = float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0))))
    opening = "down" if z[2] < -0.05 else ("up" if z[2] > 0.05 else "sideways")
    return dict(tilt_deg=tilt, opening=opening)


# Acceptance bands (Junxuan, 2026-11-29), replacing the strict judge (inverted > 170 deg, leaning: opening down and
# > 95 deg). kind -> (opening, tilt_min, tilt_max) in degrees of the object axis from world up; opening None = any.
# Plates only have to be "reasonably vertical" (a plate need not face down). Under these bands the control
# run out/full_loop/fullctl_analytic_s0-4.json has 8/25 objects placed and oriented (6/25 strict).
ACCEPT: Dict[str, Tuple[Optional[str], float, float]] = {
    "ndf_mug": ("down", 140.0, 180.0),
    "simple_cup": ("down", 140.0, 180.0),
    "bowl": ("down", 95.0, 135.0),
    "plate": (None, 60.0, 120.0),
}
UPRIGHT_BAND: Tuple[Optional[str], float, float] = ("up", 0.0, 10.0)   # any other kind (policy "upright")


def accept_band(kind: str) -> Tuple[Optional[str], float, float]:
    return ACCEPT.get(kind, UPRIGHT_BAND)


def facing_ok(kind: str, f: dict) -> bool:
    """Is a measured ``facing`` dict (tilt_deg, opening) inside the acceptance band of ``kind``?"""
    opening, lo, hi = accept_band(kind)
    if opening is not None and f.get("opening") != opening:
        return False
    return lo <= float(f["tilt_deg"]) <= hi


def strict_orientation_ok(kind: str, f: dict) -> bool:
    """The judge before 2026-11-29 (kept to re-report old runs): inverted > 170 deg; leaning: opening down and
    > 95 deg; upright < 10 deg."""
    name = MODES.get(kind, ("upright", 0.0))[0]
    if name == "inverted":
        return f["tilt_deg"] > 170.0
    if name in LEAN_MODES:
        return f["opening"] == "down" and f["tilt_deg"] > 95.0
    return f["tilt_deg"] < 10.0


def orientation_ok(env, object_id: str) -> bool:
    """Did the object end up inside its kind's acceptance band (``ACCEPT``)?"""
    return facing_ok(env.assets[object_id].kind, facing(env, object_id))


def kind_of_id(object_id: str) -> str:
    """Kind from a demo object id (mug_0 -> ndf_mug, cup_1 -> simple_cup, bowl_0, plate_0)."""
    head = object_id.rsplit("_", 1)[0]
    return {"mug": "ndf_mug", "cup": "simple_cup"}.get(head, head)


def rescore_rows(rows: list, kinds: Optional[Dict[str, str]] = None) -> dict:
    """Re-report result rows of ``scripts/demo_full_loop.py`` (``rows[i]["objects"][oid]`` with ``facing``,
    ``supports``, ``stable``) under ``ACCEPT``. Placed = resting on the rack and not on a finger (the rule of
    ``task_plan.execute_task``); success = plan complete and every object placed, stable and in band.
    Returns totals and per-seed counts for the bands and for the strict judge."""
    per, tot = [], dict(n=0, placed=0, ok_strict=0, ok_band=0, success_strict=0, success_band=0)
    for r in rows:
        objs = r.get("objects") or {}
        objs = objs.values() if isinstance(objs, dict) else objs
        c = dict(seed=r.get("seed"), n=int(r.get("n", 0)), placed=0, ok_strict=0, ok_band=0)
        all_s = all_b = bool(r.get("complete"))
        n_obj = 0
        for o in objs:
            n_obj += 1
            oid = o.get("object") or o.get("object_id")
            kind = (kinds or {}).get(oid) or kind_of_id(oid)
            sup = o.get("supports") or []
            placed = "rack" in sup and "finger" not in sup
            stable = bool(o.get("stable"))
            f = o.get("facing") or {}
            s_ok, b_ok = strict_orientation_ok(kind, f), facing_ok(kind, f)
            c["placed"] += placed
            c["ok_strict"] += placed and stable and s_ok
            c["ok_band"] += placed and stable and b_ok
            all_s &= placed and stable and s_ok
            all_b &= placed and stable and b_ok
        all_s &= n_obj == c["n"]
        all_b &= n_obj == c["n"]
        c.update(success_strict=bool(all_s), success_band=bool(all_b))
        per.append(c)
        tot["n"] += c["n"]; tot["placed"] += c["placed"]
        tot["ok_strict"] += c["ok_strict"]; tot["ok_band"] += c["ok_band"]
        tot["success_strict"] += c["success_strict"]; tot["success_band"] += c["success_band"]
    return dict(total=tot, seeds=per)


def rescore_json(path, kinds: Optional[Dict[str, str]] = None) -> dict:
    """``rescore_rows`` of a result json (``out/full_loop/*_s0-4.json``)."""
    import json
    with open(path) as fh:
        return rescore_rows(json.load(fh), kinds)


def settle_in_place(env, object_id: str, T_world_obj: np.ndarray, steps: int = 800) -> Tuple[np.ndarray, bool]:
    """Teleport the object to ``T_world_obj``, let physics settle, return (settled pose, stable).
    Leaves the environment in the settled state (planning-world use: commit the settled pose)."""
    env.set_object_T(object_id, T_world_obj)
    env.settle(steps)
    rep = env.check_stability([object_id], n_steps=400)[object_id]
    return env.T_world_obj(object_id).copy(), bool(rep["stable"])


if __name__ == "__main__":          # python -m dish_arrange.arrangement.policy out/full_loop/*_s0-4.json
    import sys
    for path in sys.argv[1:]:
        rep = rescore_json(path)
        t = rep["total"]
        print(f"{path}: placed {t['placed']}/{t['n']}, placed+stable+oriented strict {t['ok_strict']}/{t['n']}, "
              f"bands {t['ok_band']}/{t['n']}; success strict {t['success_strict']}, bands {t['success_band']}  "
              + " ".join(f"s{c['seed']}:{c['placed']}/{c['ok_strict']}/{c['ok_band']}" for c in rep["seeds"]))
