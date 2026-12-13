"""Procedural utensils with varied designs: cups, mugs, bowls and plates.

Every utensil is a thin-walled vessel of revolution described by its outer side
profile r(z):

* ``cone``  - straight wall (tumblers, tapered cups, a conical ramen-style bowl);
* ``round`` - quarter-superellipse: nearly horizontal at the bottom, curving up to a
  nearly vertical rim. Real bowls; with a high ``roundness`` it is a plate with a flat
  centre well and an upturned edge (coupe / pasta plate);
* ``belly`` - a straight or tapered wall with a bulge in the middle (rounded mugs).

The wall is a stack of bands, each a ring of tilted boxes, so curved profiles are
approximated piecewise. There is a flat floor, an optional foot ring and an optional
handle in one of several styles. All collision geometry is MuJoCo primitives, so no
mesh decomposition is needed and every design loads instantly.

Not modelled: flat-lipped dinner plates (a near-horizontal lip cannot be pinched from
above by a parallel-jaw gripper) and anything wider than 16 cm (rack slot / reach).

Object frame (``contracts.py``): origin on the body axis, z = 0 at the resting bottom,
z up, handle along +y. ``meta`` carries what grasping and planning read: ``radius``
(outer rim radius), ``wall`` (horizontal wall thickness at the rim), ``wall_normal``,
``height``, ``handle``, ``flare_deg`` (wall lean at the rim), ``profile_z`` /
``profile_r`` (outer profile) and ``category``.

``CATALOG`` names every design. ``TRAIN`` designs carry the LNDF demonstrations;
``TEST`` designs are never demonstrated and measure generalization. Use them through
``utensil_spec(object_id, design)``.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .assets import ObjectAsset

CATEGORIES = ("cup", "mug", "bowl", "plate")
FOOT_H = 0.006


@dataclass(frozen=True)
class Design:
    category: str                    # cup | mug | bowl | plate
    top_radius: float                # outer radius at the rim
    bottom_radius: float             # outer radius where the wall meets the floor
    height: float
    wall: float = 0.005              # wall thickness, normal to the wall
    profile: str = "cone"            # cone | round | belly
    roundness: float = 2.0           # round: superellipse exponent (2 bowl, 3-4 plate)
    lean: float = 0.12               # round: straight fraction mixed in (rim flare)
    belly: float = 0.0               # belly: bulge at mid height (m)
    handle: Optional[str] = None     # None | "c" | "loop" | "square" | "tall"
    handle_size: float = 1.0
    foot: bool = False               # foot ring under the floor
    mass: float = 0.18
    rgba: tuple = (0.85, 0.85, 0.9, 1.0)
    split: str = "train"             # train | test


def _d(category, top, bottom, height, split, **kw):
    return Design(category, top, bottom, height, split=split, **kw)


ROUND_BOWL = dict(profile="round", roundness=2.0, lean=0.12)
PLATE = dict(profile="round", roundness=3.5, lean=0.08, wall=0.004)

# Meters. Training and test designs differ in size, profile, flare, handle style and
# foot, so a test object is never a rescaled training object.
CATALOG: Dict[str, Design] = {
    # Cups / tumblers: no handle.
    "cup_straight":       _d("cup", 0.030, 0.030, 0.100, "train", rgba=(0.90, 0.45, 0.20, 1)),
    "cup_tapered":        _d("cup", 0.034, 0.026, 0.110, "train", rgba=(0.30, 0.45, 0.80, 1)),
    "cup_tall":           _d("cup", 0.029, 0.027, 0.130, "train", rgba=(0.80, 0.30, 0.30, 1)),
    "cup_belly":          _d("cup", 0.031, 0.028, 0.100, "train", profile="belly", belly=0.004,
                             rgba=(0.95, 0.75, 0.25, 1)),
    "cup_flared_test":    _d("cup", 0.038, 0.024, 0.105, "test", rgba=(0.20, 0.70, 0.70, 1)),
    "cup_slim_test":      _d("cup", 0.026, 0.025, 0.120, "test", rgba=(0.60, 0.40, 0.80, 1), foot=True),
    "cup_round_test":     _d("cup", 0.035, 0.024, 0.092, "test", profile="round", roundness=2.0, lean=0.5,
                             rgba=(0.95, 0.55, 0.55, 1)),
    # Mugs: handle on +y; the rim pinch belongs away from the handle.
    "mug_classic":        _d("mug", 0.035, 0.035, 0.100, "train", handle="c", rgba=(0.85, 0.85, 0.90, 1)),
    "mug_tall_loop":      _d("mug", 0.032, 0.030, 0.120, "train", handle="loop", rgba=(0.20, 0.30, 0.55, 1)),
    "mug_belly":          _d("mug", 0.034, 0.031, 0.095, "train", profile="belly", belly=0.005,
                             handle="loop", rgba=(0.55, 0.20, 0.20, 1)),
    "mug_tapered_test":   _d("mug", 0.037, 0.029, 0.105, "test", handle="square", handle_size=0.8,
                             rgba=(0.25, 0.60, 0.35, 1)),
    "mug_belly_test":     _d("mug", 0.033, 0.030, 0.100, "test", profile="belly", belly=0.006,
                             handle="c", handle_size=1.1, rgba=(0.90, 0.60, 0.20, 1)),
    "mug_slim_tall_test": _d("mug", 0.029, 0.029, 0.125, "test", handle="tall", rgba=(0.70, 0.70, 0.30, 1)),
    # Bowls: round profiles (one conical), often a foot ring.
    "bowl_rice":          _d("bowl", 0.052, 0.030, 0.055, "train", foot=True, rgba=(0.20, 0.55, 0.40, 1),
                             **ROUND_BOWL),
    "bowl_cereal":        _d("bowl", 0.062, 0.035, 0.055, "train", rgba=(0.85, 0.80, 0.65, 1), **ROUND_BOWL),
    "bowl_wide":          _d("bowl", 0.066, 0.040, 0.050, "train", foot=True, rgba=(0.40, 0.55, 0.75, 1),
                             **ROUND_BOWL),
    "bowl_conical_test":  _d("bowl", 0.058, 0.030, 0.060, "test", rgba=(0.75, 0.35, 0.25, 1)),
    "bowl_small_test":    _d("bowl", 0.046, 0.028, 0.048, "test", foot=True, rgba=(0.35, 0.65, 0.55, 1),
                             **ROUND_BOWL),
    "bowl_large_test":    _d("bowl", 0.070, 0.042, 0.062, "test", rgba=(0.90, 0.90, 0.80, 1), **ROUND_BOWL),
    # Plates: flat centre well, upturned edge.
    "plate_dessert":      _d("plate", 0.075, 0.055, 0.028, "train", mass=0.24, rgba=(0.92, 0.92, 0.94, 1),
                             **PLATE),
    "plate_salad":        _d("plate", 0.070, 0.050, 0.026, "train", mass=0.22, foot=True,
                             rgba=(0.80, 0.85, 0.90, 1), **PLATE),
    "plate_pasta":        _d("plate", 0.078, 0.045, 0.036, "train", mass=0.25, rgba=(0.85, 0.80, 0.75, 1),
                             **PLATE),
    "plate_coupe_test":   _d("plate", 0.080, 0.058, 0.030, "test", mass=0.25, foot=True,
                             rgba=(0.70, 0.75, 0.85, 1), **PLATE),
    "plate_side_test":    _d("plate", 0.066, 0.050, 0.025, "test", mass=0.20, rgba=(0.95, 0.90, 0.80, 1),
                             **PLATE),
}

TRAIN = [k for k, d in CATALOG.items() if d.split == "train"]
TEST = [k for k, d in CATALOG.items() if d.split == "test"]


def designs(category: Optional[str] = None, split: Optional[str] = None):
    return [k for k, d in CATALOG.items()
            if (category is None or d.category == category) and (split is None or d.split == split)]


# --------------------------------------------------------------------------- profile
def _shape(d: Design, t):
    """Outer radius at body-height fraction t in [0, 1] (0 = floor, 1 = rim)."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    rb, rt = d.bottom_radius, d.top_radius
    if d.profile == "round":
        e = d.roundness
        ell = (1.0 - (1.0 - t) ** e) ** (1.0 / e)
        f = (1.0 - d.lean) * ell + d.lean * t
        return rb + (rt - rb) * f
    r = rb + (rt - rb) * t
    if d.profile == "belly":
        r = r + d.belly * np.sin(np.pi * t)
    return r


def profile(d: Design, n_fine: int = 400):
    """Outer profile (z, r) knots in the object frame, from the floor (z = foot) to the rim."""
    lift = FOOT_H if d.foot else 0.0
    t = np.linspace(0.0, 1.0, n_fine)
    return lift + t * (d.height - lift), _shape(d, t)


def _bands(d: Design):
    """Piecewise-straight approximation: knots at equal arc length (1 band for a cone)."""
    z, r = profile(d)
    if d.profile == "cone":
        return np.array([z[0], z[-1]]), np.array([r[0], r[-1]])
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(z), np.diff(r)))]
    n = 7 if d.profile == "round" else 5
    idx = np.searchsorted(s, np.linspace(0, s[-1], n + 1))
    idx = np.clip(idx, 0, len(z) - 1)
    return z[idx], r[idx]


def outer_r(meta, z) -> float:
    return float(np.interp(z, meta["profile_z"], meta["profile_r"]))


def lean_at(meta, z) -> float:
    """Outward lean of the wall from vertical at height z (rad)."""
    zs, rs = np.asarray(meta["profile_z"]), np.asarray(meta["profile_r"])
    h = 0.003
    z0, z1 = max(z - h, zs[0]), min(z + h, zs[-1])
    return float(np.arctan2(np.interp(z1, zs, rs) - np.interp(z0, zs, rs), max(z1 - z0, 1e-6)))


# --------------------------------------------------------------------------- handle
def _handle_path(d: Design, zs, rs):
    s = d.handle_size
    if d.handle == "c":
        reach, z0, z1 = 0.028 * s, 0.30, 0.78
        pts = [(0.0, 0.0, z1), (0.0, reach, z1), (0.0, reach, z0), (0.0, 0.0, z0)]
        tube = 0.0055
    elif d.handle == "square":
        reach, z0, z1 = 0.026 * s, 0.25, 0.80
        pts = [(0.0, 0.0, z1), (0.0, reach, z1), (0.0, reach, z0), (0.0, 0.0, z0)]
        tube = 0.0065
    elif d.handle == "tall":
        reach, z0, z1 = 0.022 * s, 0.15, 0.88
        pts = [(0.0, 0.0, z1), (0.0, reach, z1 - 0.05), (0.0, reach, z0 + 0.05), (0.0, 0.0, z0)]
        tube = 0.005
    elif d.handle == "loop":
        reach, z0, z1 = 0.030 * s, 0.25, 0.78
        zc, rz = (z0 + z1) / 2, (z1 - z0) / 2
        pts = [(0.0, reach * np.sin(t), zc + rz * np.cos(t)) for t in np.linspace(0, np.pi, 8)]
        tube = 0.005
    else:
        raise ValueError(d.handle)
    out = []
    for x, y, zf in pts:
        z = zf * d.height if zf <= 1.0 else zf
        r = float(np.interp(z, zs, rs)) - 0.5 * d.wall
        out.append(np.array([x, r + y, z]))
    return out, tube


def _sample_segment_tube(p0, p1, tube, n, rng):
    t = rng.random(n)
    axis = p1 - p0
    a = axis / max(np.linalg.norm(axis), 1e-9)
    u = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(a, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    phi = rng.uniform(0, 2 * np.pi, n)
    return p0 + t[:, None] * axis + tube * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# --------------------------------------------------------------------------- builder
def make_utensil(design_name: str, name: Optional[str] = None, rgba=None, mass: Optional[float] = None,
                 n_wall: int = 20, n_surface_points: int = 4096) -> ObjectAsset:
    d = CATALOG[design_name]
    name = name or design_name
    rgba = rgba if rgba is not None else d.rgba
    mass = mass if mass is not None else d.mass
    color = " ".join(f"{c:.3f}" for c in rgba)
    lift = FOOT_H if d.foot else 0.0
    H = d.height
    zs_fine, rs_fine = profile(d)
    kz, kr = _bands(d)
    w = d.wall
    boxes = []
    for (z0, r0), (z1, r1) in zip(zip(kz[:-1], kr[:-1]), zip(kz[1:], kr[1:])):
        th = float(np.arctan2(r1 - r0, z1 - z0))          # lean from vertical, outward positive
        L = float(np.hypot(r1 - r0, z1 - z0))
        # Box inside the outer surface: shift the outer midpoint inward along the normal.
        rc = 0.5 * (r0 + r1) - (w / 2) * np.cos(th)
        zc = 0.5 * (z0 + z1) + (w / 2) * np.sin(th)
        half_len = L / 2 + (0.0015 if len(kz) > 2 else 0.0)
        if len(kz) == 2:
            # Single cone: outer bottom corner at z = lift, inner top corner at z = H.
            half_len = (z1 - z0) / (2 * np.cos(th)) - (w / 2) * np.tan(th)
            zc = lift + (z1 - z0) / 2
            rc = 0.5 * (r0 + r1) - (w / 2) / np.cos(th)
        boxes.append((rc, zc, th, half_len, max(r0, r1) * np.tan(np.pi / n_wall) * 1.08))
    floor_t = max(w, 0.004)
    path = None
    n_parts = len(boxes) * n_wall + 2 + (1 if d.foot else 0)
    if d.handle:
        path, tube = _handle_path(d, zs_fine, rs_fine)
        n_parts += len(path) - 1
    part_mass = mass / n_parts
    geoms = []
    for rc, zc, th, half_len, seg_half in boxes:
        qy = np.array([np.cos(th / 2), 0, np.sin(th / 2), 0])
        for i in range(n_wall):
            a = 2 * np.pi * (i + 0.5) / n_wall
            q = _qmul(np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), qy)
            geoms.append(
                f'<geom class="object_collision" type="box" size="{w/2:.4f} {seg_half:.4f} {half_len:.4f}" '
                f'pos="{rc*np.cos(a):.4f} {rc*np.sin(a):.4f} {zc:.4f}" '
                f'quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}" mass="{part_mass:.4f}" rgba="{color}" group="0"/>')
    r_floor = float(rs_fine[0]) - 0.5 * w
    geoms.append(
        f'<geom class="object_collision" type="cylinder" size="{r_floor:.4f} {floor_t/2:.4f}" '
        f'pos="0 0 {lift + floor_t/2:.4f}" mass="{2 * part_mass:.4f}" rgba="{color}" group="0"/>')
    if d.foot:
        geoms.append(
            f'<geom class="object_collision" type="cylinder" size="{0.75 * rs_fine[0]:.4f} {FOOT_H/2:.4f}" '
            f'pos="0 0 {FOOT_H/2:.4f}" mass="{part_mass:.4f}" rgba="{color}" group="0"/>')
    if path is not None:
        for p0, p1 in zip(path[:-1], path[1:]):
            geoms.append(
                f'<geom class="object_collision" type="capsule" size="{tube:.4f}" '
                f'fromto="{p0[0]:.4f} {p0[1]:.4f} {p0[2]:.4f} {p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f}" '
                f'mass="{part_mass:.4f}" rgba="{color}" group="0"/>')

    # Surface samples, area-weighted: outer and inner wall, rim, floor (both faces), handle.
    rng = np.random.default_rng(zlib.crc32(design_name.encode()))
    n = n_surface_points
    n_handle = n // 8 if path is not None else 0
    n_floor = n // 6
    n_rim = n // 20
    n_wall_pts = n - n_handle - n_floor - n_rim
    ds = np.hypot(np.diff(zs_fine), np.diff(rs_fine))
    zm, rm = 0.5 * (zs_fine[1:] + zs_fine[:-1]), 0.5 * (rs_fine[1:] + rs_fine[:-1])
    thm = np.arctan2(np.diff(rs_fine), np.diff(zs_fine))
    seg = rng.choice(len(ds), n_wall_pts, p=ds * rm / np.sum(ds * rm))
    u = rng.random(n_wall_pts)
    zz = zs_fine[seg] + u * (zs_fine[seg + 1] - zs_fine[seg])
    rr = rs_fine[seg] + u * (rs_fine[seg + 1] - rs_fine[seg])
    inner = rng.random(n_wall_pts) < 0.5
    rr = rr - np.where(inner, w * np.cos(thm[seg]), 0.0)
    zz = zz + np.where(inner, w * np.sin(thm[seg]), 0.0)
    phi = rng.uniform(0, 2 * np.pi, n_wall_pts)
    wall_pts = np.stack([rr * np.cos(phi), rr * np.sin(phi), zz], 1)
    th_top = float(thm[-1])
    w_h = w / np.cos(th_top)
    phi = rng.uniform(0, 2 * np.pi, n_rim)
    rr = rs_fine[-1] - rng.random(n_rim) * w_h
    rim_pts = np.stack([rr * np.cos(phi), rr * np.sin(phi), np.full(n_rim, H)], 1)
    phi = rng.uniform(0, 2 * np.pi, n_floor)
    rr = (rs_fine[0] - w) * np.sqrt(rng.random(n_floor))
    fz = np.where(rng.random(n_floor) < 0.5, lift + floor_t, 0.0)
    floor_pts = np.stack([rr * np.cos(phi), rr * np.sin(phi), fz], 1)
    parts = [wall_pts, rim_pts, floor_pts]
    if path is not None:
        lengths = np.array([np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])])
        counts = np.maximum(1, np.round(n_handle * lengths / lengths.sum()).astype(int))
        for (p0, p1), k in zip(zip(path[:-1], path[1:]), counts):
            parts.append(_sample_segment_tube(p0, p1, tube, k, rng))
    pts = np.concatenate(parts).astype(np.float32)

    r_max = float(rs_fine.max())
    reach = (max(p[1] for p in path) + tube) if path is not None else 0.0
    ext = np.array([2 * r_max, r_max + max(r_max, reach), H])
    meta = dict(radius=float(rs_fine[-1]), height=H, wall=float(w_h), wall_normal=float(w),
                handle=d.handle is not None, handle_style=d.handle, flare_deg=float(np.degrees(th_top)),
                bottom_radius=float(rs_fine[0]), max_radius=r_max, category=d.category, design=design_name,
                split=d.split, foot=d.foot, profile=d.profile,
                profile_z=[float(v) for v in zs_fine[::8]] + [float(zs_fine[-1])],
                profile_r=[float(v) for v in rs_fine[::8]] + [float(rs_fine[-1])])
    return ObjectAsset(name=name, kind=f"utensil_{d.category}", extents=ext, height=H,
                       radius_xy=float(max(r_max, reach)), mass=mass,
                       mesh_assets_xml="", body_geoms_xml="\n".join(geoms),
                       surface_points=pts, meta=meta)


# --------------------------------------------------------------------------- grasp geometry
def rim_pinch(asset, depth: Optional[float] = None, azimuth_deg: Optional[float] = None,
              align: float = 1.0) -> np.ndarray:
    """T_obj_tcp of a pinch of the rim wall from above (the demonstration grasp).

    One finger inside, one outside the wall, ``depth`` below the rim (measured along z),
    closing across the wall. The default azimuth is opposite the handle (-y) so the hand is
    clear of it. ``align`` (0..1) tilts the hand by that fraction of the wall's local lean;
    at 1 the pads lie parallel to the wall. Vertical pads on a slanted wall touch it only
    along their edges, which act as a hinge, and the dish swings in the hand. A low plate
    cannot always take the full tilt: the hand would reach the table.
    """
    meta = asset.meta
    H = meta["height"]
    if depth is None:
        depth = {"plate": 0.012, "bowl": 0.018}.get(meta["category"], 0.022)
    depth = min(depth, H - 0.012)
    az = np.radians(-90.0 if azimuth_deg is None else azimuth_deg)
    z = H - depth
    lean = lean_at(meta, z)
    th = lean * float(align)
    r_mid = outer_r(meta, z) - 0.5 * meta["wall_normal"] / np.cos(lean)
    radial = np.array([np.cos(az), np.sin(az), 0.0])
    point = r_mid * radial + np.array([0.0, 0.0, z])
    zax = -np.sin(th) * radial + np.array([0.0, 0.0, -np.cos(th)])    # down along the wall
    y = np.cos(th) * radial + np.array([0.0, 0.0, -np.sin(th)])       # across the wall
    x = np.cross(y, zax)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, zax], 1)
    T[:3, 3] = point
    return T


def pre_grasp_width(asset) -> float:
    """Per-finger opening for a rim pinch: the wall plus clearance on each side.

    Clearance is 1.6 cm, but at most half the inner radius minus 3 mm: the finger body is
    much thicker than its pad, and in a narrow cup the inner finger otherwise clips the far
    rim on the way down (and pushes the far wall when it opens at release).
    """
    meta = asset.meta
    inner = meta.get("radius", 0.04) - meta.get("wall", 0.005)
    clearance = min(0.016, 0.5 * inner - 0.003)
    return float(min(0.04, meta.get("wall", 0.005) / 2 + max(clearance, 0.006)))


def classify_grasp(asset, T_obj_tcp: np.ndarray) -> str:
    """Where a grasp sits on a utensil: ``rim`` | ``wall`` | ``handle`` | ``bottom`` | ``off``.

    ``rim``: pinch point within 3.5 cm below the rim top, on the wall (radially within 1 cm
    of its mid-surface), approach pointing down.
    """
    meta = asset.meta
    p = T_obj_tcp[:3, 3]
    H = meta["height"]
    r = float(np.hypot(p[0], p[1]))
    if meta.get("handle"):
        pts = np.asarray(asset.surface_points)
        handle_pts = pts[np.hypot(pts[:, 0], pts[:, 1]) > meta.get("max_radius", meta["radius"]) + 0.004]
        if len(handle_pts) and np.min(np.linalg.norm(handle_pts - p, axis=1)) < 0.012:
            return "handle"
    zc = float(np.clip(p[2], meta["profile_z"][0], H))
    wall_r = outer_r(meta, zc) - 0.5 * meta["wall_normal"] / np.cos(lean_at(meta, zc))
    on_wall = abs(r - wall_r) < 0.010 and -0.005 < p[2] < H + 0.01
    if on_wall and H - p[2] < 0.035 and T_obj_tcp[2, 2] < -0.7:
        return "rim"
    if on_wall:
        return "wall" if p[2] > 0.3 * H else "bottom"
    return "off"


def utensil_spec(object_id: str, design_name: str):
    """``ObjectSpec`` for a catalog design, with the design's own mass and colour."""
    from .scene import ObjectSpec

    d = CATALOG[design_name]
    return ObjectSpec(object_id, "utensil", design=design_name, mass=d.mass, rgba=tuple(d.rgba))
