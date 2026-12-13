"""Object asset preparation.

Two kinds of objects are supported:

1. NDF ShapeNet mugs (third_party/ndf_objects/mug_centered_obj_normalized/<id>/models/model_normalized.obj).
   These are non-convex (hollow body + handle). MuJoCo collides meshes by their
   convex hull, so we run V-HACD convex decomposition (flood-fill voxelization,
   after stripping any 'liquid surface' faces that seal the cavity) once per
   (mug, scale) and cache the pieces under dish_arrange/assets/objects/mug_<id>_s<scale>/.
   The object frame follows contracts.py: xy bbox center, z=0 at the bottom,
   z up (ShapeNet y-up is rotated by +90 deg about x, same as NDF's
   "upright_orientation").

2. A procedural "simple cup" built from box primitives (hollow cylinder +
   handle). This is the "easy object" for the Week 1-2 baseline: its body
   diameter fits inside the 8 cm gripper opening.

Both produce an `ObjectAsset` with the MJCF snippets needed by scene.py.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
ASSET_DIR = PKG_DIR / "assets"
OBJECT_CACHE_DIR = ASSET_DIR / "objects"
REPO_DIR = PKG_DIR.parent
NDF_MUG_DIR = REPO_DIR / "third_party" / "ndf_objects" / "mug_centered_obj_normalized"

NDF_DEFAULT_SCALE = 0.3   # NDF's MESH_SCALE_DEFAULT (eval cfg); range used there: 0.2-0.4

# NDF mugs (id prefixes) verified to decompose cleanly (hollow cavity, sane rim,
# handle detected). Some ShapeNet mugs are malformed (e.g. 1038e4ea: handle above
# the rim, liquid body inside); keep those out of default scenes.
DEFAULT_MUGS = ["10c2b3ea", "10f6e090", "1305b926", "15bd6225", "127944b6"]


@dataclass
class ObjectAsset:
    """Everything scene.py needs to instantiate one rigid object."""
    name: str                       # asset name (not the object_id)
    kind: str                       # "ndf_mug" | "simple_cup"
    extents: np.ndarray             # (3,) full xyz size in the object frame
    height: float                   # z extent (bottom at z=0)
    radius_xy: float                # circumscribed xy radius, for spawn-overlap tests
    mass: float
    mesh_assets_xml: str = ""       # <mesh .../> lines (inside <asset>)
    body_geoms_xml: str = ""        # <geom .../> lines (inside the object <body>)
    surface_points: Optional[np.ndarray] = None   # (N,3) samples in object frame
    meta: dict = field(default_factory=dict)


def list_ndf_mugs() -> List[str]:
    if not NDF_MUG_DIR.exists():
        return []
    return sorted(p.name for p in NDF_MUG_DIR.iterdir()
                  if (p / "models" / "model_normalized.obj").exists())


def _ndf_mug_path(mug_id: str) -> Path:
    cands = [m for m in list_ndf_mugs() if m.startswith(mug_id)]
    if len(cands) != 1:
        raise FileNotFoundError(f"mug id {mug_id!r} matches {len(cands)} NDF mugs")
    return NDF_MUG_DIR / cands[0] / "models" / "model_normalized.obj"


def _fit_body_axis(pts: np.ndarray, n_iter: int = 4, inlier_tol: float = 0.01):
    """Robust 2D circle fit (Kasa) to xy points; returns (center_xy, radius)."""
    P = pts[:, :2]
    w = np.ones(len(P), bool)
    c, R = P.mean(0), 0.05
    for _ in range(n_iter):
        Q = P[w]
        A = np.c_[2 * Q, np.ones(len(Q))]
        b = (Q ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        c = sol[:2]
        R = np.sqrt(max(sol[2] + c @ c, 1e-8))
        res = np.abs(np.linalg.norm(P - c, axis=1) - R)
        w = res < inlier_tol
        if w.sum() < 20:
            break
    return c, R


def _load_upright_mug(mug_id: str, scale: float):
    """Load an NDF mug as a single trimesh in the object frame.

    Object frame: z up (ShapeNet y-up rotated +90 deg about x, as in NDF), z=0 at
    the bottom, and the xy origin on the mug BODY axis (robust circle fit to the
    outer wall at mid height), so the handle direction is the xy offset of the
    bounding-box center.
    """
    import trimesh
    mesh = trimesh.load(_ndf_mug_path(mug_id), force="mesh", process=False)
    R = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])   # y-up -> z-up
    mesh.apply_transform(R)
    mesh.apply_scale(scale)
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    H = mesh.bounds[1][2]
    pts, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
    pts = np.asarray(pts)
    mid = pts[(pts[:, 2] > 0.3 * H) & (pts[:, 2] < 0.6 * H)]
    # Outer-wall candidates: the largest-radius points in each of 36 sectors about the bbox center.
    th = np.arctan2(mid[:, 1], mid[:, 0])
    r = np.linalg.norm(mid[:, :2], axis=1)
    sec = ((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    outer = np.concatenate([np.where((sec == k) & (r >= np.percentile(r[sec == k], 85)))[0]
                            for k in range(36) if (sec == k).any()])
    c, _ = _fit_body_axis(mid[outer])
    mesh.apply_translation([-c[0], -c[1], 0.0])
    return mesh


def _remove_lid_faces(mesh, body_radius_frac: float = 0.8, z_min_frac: float = 0.15):
    """Drop horizontal faces inside the mug body above the floor.

    Many ShapeNet mugs contain a 'liquid surface' or lid disc that seals the
    cavity; convex decomposers then treat the interior as solid. Faces that are
    near-horizontal, inside the body radius and above z_min_frac*height are removed.
    """
    import trimesh
    H = mesh.bounds[1][2]
    c = mesh.triangles_center
    n = mesh.face_normals
    r_xy = np.linalg.norm(c[:, :2], axis=1)
    body_r = np.percentile(np.linalg.norm(mesh.vertices[:, :2], axis=1), 60)
    lid = (np.abs(n[:, 2]) > 0.9) & (r_xy < body_radius_frac * body_r) & (c[:, 2] > z_min_frac * H)
    if lid.any():
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[~lid], process=False)
    return mesh, int(lid.sum())


def cavity_check(hulls, height: float, n_probe: int = 14):
    """Fraction of probe points along the mug axis / inner ring that lie inside any hull (0 = hollow)."""
    H = height
    probe = np.array([[0, 0, z] for z in np.linspace(0.3 * H, 0.95 * H, 6)] +
                     [[0.02 * np.cos(a), 0.02 * np.sin(a), 0.6 * H] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    inside = np.zeros(len(probe), bool)
    for h in hulls:
        nrm, cen = h.face_normals, h.triangles_center
        inside |= (((probe[:, None, :] - cen[None]) * nrm[None]).sum(-1) <= 1e-6).all(1)
    return float(inside.mean())


def decompose_vhacd(mesh, max_hulls: int = 40, resolution: int = 400000, max_vertices: int = 64):
    """V-HACD (flood-fill voxelization keeps open cavities empty). Returns list of trimesh hulls."""
    import trimesh
    import vhacdx
    parts = vhacdx.compute_vhacd(mesh.vertices.astype(np.float64), mesh.faces.astype(np.uint32),
                                 maxConvexHulls=max_hulls, resolution=resolution,
                                 minimumVolumePercentErrorAllowed=0.5, maxRecursionDepth=12,
                                 shrinkWrap=True, fillMode="flood", maxNumVerticesPerCH=max_vertices,
                                 minEdgeLength=2, findBestPlane=False)
    hulls = []
    for v, f in parts:
        if len(v) < 4:
            continue
        h = trimesh.Trimesh(v, f, process=True).convex_hull
        if h.volume > 1e-9:
            hulls.append(h)
    return hulls


def decompose_shell(mesh, n_sectors: int = 16, n_bands: int = 3, n_handle_segments: int = 8,
                    n_samples: int = 60000, seed: int = 0, min_thickness: float = 0.003):
    """Geometric convex decomposition specialised for mug-like shapes.

    Surface samples are split into floor / wall / handle / interior junk. Wall
    samples are binned by angular sector x height band and each bin's convex hull
    is one piece; the handle is binned by angle around its own centroid (arc
    segments) so the handle hole survives. Interior junk (liquid bodies, spoons,
    inner lids that some ShapeNet mugs contain) is discarded. The cavity can never
    be filled by construction. Each wall piece bulges into the cavity by
    R*(1-cos(pi/n_sectors)) (~1.4 mm at 16 sectors). Assumes the body axis is the z axis.
    """
    import trimesh
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    pts = np.asarray(pts)
    H = mesh.bounds[1][2]
    r = np.linalg.norm(pts[:, :2], axis=1)
    th = np.arctan2(pts[:, 1], pts[:, 0])
    z = pts[:, 2]

    # Outer body radius profile per height band: median over sectors of the sector max radius.
    prof_bands = 12
    band = np.clip((z / H * prof_bands).astype(int), 0, prof_bands - 1)
    sec24 = ((th + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    R_body = np.full(prof_bands, np.nan)
    for b in range(prof_bands):
        mb = band == b
        if mb.sum() < 50:
            continue
        sec_max = np.array([r[mb & (sec24 == s)].max() if (mb & (sec24 == s)).any() else np.nan for s in range(24)])
        R_body[b] = np.nanmedian(sec_max)
    # Fill gaps (e.g. top band above the rim) from neighbours.
    ok = ~np.isnan(R_body)
    R_body = np.interp(np.arange(prof_bands), np.where(ok)[0], R_body[ok])
    Rb = R_body[band]

    handle = r > Rb * 1.06 + 0.004
    # Inner floor height from central points low in the mug.
    central = (r < 0.5 * Rb) & (z < 0.3 * H)
    z_floor = float(np.percentile(z[central], 90)) if central.sum() > 50 else 0.008
    z_floor = float(min(max(z_floor, 0.003), 0.25 * H))
    floor = (~handle) & (z <= z_floor + 0.002)
    wall_max = max(0.015, 0.12 * np.nanmax(R_body))
    junk = (~handle) & (~floor) & (r < Rb - wall_max)
    wall = (~handle) & (~floor) & (~junk)

    hulls = []

    def add_hull(p):
        if len(p) < 8:
            return
        h = trimesh.Trimesh(p).convex_hull
        if h.volume > 1e-9:
            hulls.append(h)

    # Thickened copies: wall points pushed toward the axis, floor points pushed up.
    radial = np.zeros_like(pts)
    radial[:, :2] = pts[:, :2] / np.maximum(r, 1e-6)[:, None]
    wall_in = pts - min_thickness * radial
    floor_up = pts + np.array([0.0, 0.0, min_thickness])

    add_hull(np.vstack([pts[floor], floor_up[floor]]))
    sec = ((th + np.pi) / (2 * np.pi) * n_sectors).astype(int) % n_sectors
    zb = np.clip(((z - z_floor) / max(H - z_floor, 1e-6) * n_bands).astype(int), 0, n_bands - 1)
    for s_ in range(n_sectors):
        for b in range(n_bands):
            m_ = wall & (sec == s_) & (zb == b)
            add_hull(np.vstack([pts[m_], wall_in[m_]]))

    # Rim statistics for grasp scripting: body rim height and outer/inner radius
    # just below the rim on non-handle sectors.
    rim_z = float(np.percentile(z[wall], 99.5)) if wall.any() else H
    near_rim = wall & (z > rim_z - 0.03) & (z <= rim_z)
    handle_dir = np.arctan2(*pts[handle, :2].mean(0)[::-1]) if handle.sum() > 50 else None
    if handle_dir is not None:
        ang = np.abs(((th - handle_dir + np.pi) % (2 * np.pi)) - np.pi)
        near_rim &= ang > np.radians(60)
    if near_rim.sum() > 50:
        sec_r = [r[near_rim & (sec == k)] for k in range(n_sectors)]
        outer = np.array([np.percentile(x, 95) for x in sec_r if len(x) > 10])
        inner = np.array([np.percentile(x, 5) for x in sec_r if len(x) > 10])
        rim_outer, rim_inner = float(np.median(outer)), float(np.median(inner))
    else:
        rim_outer = rim_inner = float(np.nanmax(R_body))
    wall_thickness = float(max(rim_outer - rim_inner, min_thickness))
    if handle.sum() > 50:
        hp = pts[handle]
        c = hp.mean(0)
        u = c[:2] / (np.linalg.norm(c[:2]) + 1e-9)
        a_rad = hp[:, :2] @ u
        phi = np.arctan2(hp[:, 2] - c[2], a_rad - (c[:2] @ u))
        seg = ((phi + np.pi) / (2 * np.pi) * n_handle_segments).astype(int) % n_handle_segments
        for k in range(n_handle_segments):
            add_hull(hp[seg == k])
    info = dict(z_floor=z_floor, n_handle_points=int(handle.sum()), n_junk_points=int(junk.sum()),
                n_wall_points=int(wall.sum()), R_body=R_body.round(4).tolist(),
                rim_z=rim_z, rim_outer_radius=rim_outer, rim_inner_radius=rim_inner,
                wall_thickness=wall_thickness,
                handle_dir_deg=(float(np.degrees(handle_dir)) if handle_dir is not None else None),
                clean_points=pts[~junk])
    return hulls, info


def prepare_ndf_mug(mug_id: str, scale: float = NDF_DEFAULT_SCALE, mass: float = 0.3,
                    decomposer: str = "shell", max_hulls: int = 40, n_surface_points: int = 4096,
                    force: bool = False, verbose: bool = True) -> ObjectAsset:
    """Convert an NDF mug into a cached, convex-decomposed MuJoCo asset."""
    import trimesh
    full_id = _ndf_mug_path(mug_id).parent.parent.name
    short = full_id[:8]
    name = f"mug_{short}_s{scale:.3f}".replace(".", "p")
    if decomposer != "shell":
        name += f"_{decomposer}"
    out = OBJECT_CACHE_DIR / name
    meta_path = out / "meta.json"

    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
    else:
        out.mkdir(parents=True, exist_ok=True)
        mesh = _load_upright_mug(full_id, scale)
        coll_mesh, n_lid = _remove_lid_faces(mesh)
        coll_mesh.export(out / "visual.obj")   # visual = lid-stripped mesh

        t0 = time.time()
        if decomposer == "shell":
            hulls, info = decompose_shell(coll_mesh)
        elif decomposer == "vhacd":
            hulls, info = decompose_vhacd(coll_mesh, max_hulls=max_hulls), {}
        else:
            raise ValueError(decomposer)
        pieces, total_vol = [], 0.0
        for k, hull in enumerate(hulls):
            hull.export(out / f"coll_{k:02d}.obj")
            pieces.append(f"coll_{k:02d}.obj")
            total_vol += hull.volume
        H = mesh.bounds[1][2]
        filled = cavity_check(hulls, H)
        if verbose:
            print(f"[assets] {name}: removed {n_lid} lid faces, {decomposer} -> {len(pieces)} pieces "
                  f"in {time.time()-t0:.1f}s, cavity filled fraction {filled:.2f}")

        # Surface samples for point-cloud observations: exclude interior junk.
        clean = info.pop("clean_points", None)
        if clean is None:
            clean, _ = trimesh.sample.sample_surface(coll_mesh, n_surface_points, seed=0)
        rng = np.random.default_rng(0)
        pts = np.asarray(clean)[rng.choice(len(clean), min(n_surface_points, len(clean)), replace=False)]
        np.save(out / "surface_points.npy", pts.astype(np.float32))

        lo, hi = mesh.bounds
        meta = dict(full_id=full_id, scale=scale, pieces=pieces, bounds=[lo.tolist(), hi.tolist()],
                    hull_volume=total_vol, n_lid_faces=n_lid, cavity_filled_fraction=filled,
                    decomposer=decomposer, decomposer_info=info)
        meta_path.write_text(json.dumps(meta, indent=1))

    lo, hi = np.array(meta["bounds"])
    extents = hi - lo
    density = mass / max(meta["hull_volume"], 1e-6)
    rel = f"objects/{name}"
    mesh_lines = [f'<mesh name="{name}_visual" file="{rel}/visual.obj"/>']
    geom_lines = [f'<geom class="object_visual" mesh="{name}_visual" rgba="0.85 0.85 0.9 1"/>']
    for k, piece in enumerate(meta["pieces"]):
        mesh_lines.append(f'<mesh name="{name}_c{k:02d}" file="{rel}/{piece}"/>')
        geom_lines.append(f'<geom class="object_collision" mesh="{name}_c{k:02d}" density="{density:.1f}"/>')
    pts = np.load(out / "surface_points.npy")
    return ObjectAsset(name=name, kind="ndf_mug", extents=extents, height=float(extents[2]),
                       radius_xy=float(np.linalg.norm(pts[:, :2], axis=1).max()), mass=mass,
                       mesh_assets_xml="\n".join(mesh_lines), body_geoms_xml="\n".join(geom_lines),
                       surface_points=pts, meta=meta)


def make_simple_cup(name: str = "simple_cup", radius: float = 0.035, height: float = 0.10,
                    wall: float = 0.006, n_wall: int = 12, handle: bool = True,
                    mass: float = 0.15, n_surface_points: int = 4096,
                    rgba=(0.9, 0.6, 0.3, 1.0), kind: str = "simple_cup") -> ObjectAsset:
    """A hollow cup from box primitives. Body diameter 7 cm fits the 8 cm gripper."""
    geoms = []
    color = " ".join(f"{c:.3f}" for c in rgba)
    # Approximate mass split: walls + bottom (+ handle)
    n_parts = n_wall + 1 + (3 if handle else 0)
    part_mass = mass / n_parts
    seg_half = radius * np.tan(np.pi / n_wall) * 1.05   # half-length of each wall segment
    for i in range(n_wall):
        a = 2 * np.pi * i / n_wall
        cx, cy = (radius - wall / 2) * np.cos(a), (radius - wall / 2) * np.sin(a)
        quat = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        geoms.append(
            f'<geom class="object_collision" type="box" size="{wall/2:.4f} {seg_half:.4f} {height/2:.4f}" '
            f'pos="{cx:.4f} {cy:.4f} {height/2:.4f}" quat="{quat[0]:.5f} 0 0 {quat[3]:.5f}" '
            f'mass="{part_mass:.4f}" rgba="{color}" group="0"/>')
    geoms.append(
        f'<geom class="object_collision" type="cylinder" size="{radius - wall:.4f} {wall/2:.4f}" '
        f'pos="0 0 {wall/2:.4f}" mass="{part_mass:.4f}" rgba="{color}" group="0"/>')
    if handle:
        # C-shaped handle on the +y side made of capsules (capsule contacts are
        # well-conditioned; identical boxes touching face-to-face can overflow
        # MuJoCo's box-box contact limit).
        h_out = 0.03
        rr = wall
        y_in, y_out = radius - wall, radius + h_out - wall
        z_top, z_bot = 0.75 * height, 0.3 * height
        for i, (p0, p1) in enumerate([((0, y_in, z_top), (0, y_out, z_top)),
                                      ((0, y_in, z_bot), (0, y_out, z_bot)),
                                      ((0, y_out, z_bot), (0, y_out, z_top))]):
            geoms.append(
                f'<geom class="object_collision" type="capsule" size="{rr:.4f}" '
                f'fromto="{p0[0]:.4f} {p0[1]:.4f} {p0[2]:.4f} {p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f}" '
                f'mass="{part_mass:.4f}" rgba="{color}" group="0"/>')
    # Surface samples: outer wall + rim + handle bar (approximate; enough for descriptors).
    rng = np.random.default_rng(0)
    n = n_surface_points
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0, height, n)
    r_in_out = np.where(rng.random(n) < 0.5, radius, radius - wall)
    pts = np.stack([r_in_out * np.cos(th), r_in_out * np.sin(th), z], 1)
    if handle:
        m = n // 8
        pts[:m] = np.stack([rng.uniform(-wall, wall, m),
                            np.full(m, radius + 0.03 - wall) + rng.uniform(-wall, wall, m),
                            rng.uniform(0.3 * height, 0.75 * height, m)], 1)
    ext = np.array([2 * radius, 2 * radius + (0.03 if handle else 0.0), height])
    return ObjectAsset(name=name, kind=kind, extents=ext, height=height,
                       radius_xy=float(np.linalg.norm(ext[:2]) / 2), mass=mass,
                       mesh_assets_xml="", body_geoms_xml="\n".join(geoms),
                       surface_points=pts.astype(np.float32),
                       meta=dict(radius=radius, height=height, wall=wall, handle=handle))


def make_bowl(name: str = "bowl", radius: float = 0.042, height: float = 0.05,
              wall: float = 0.005, mass: float = 0.18,
              rgba=(0.20, 0.55, 0.40, 1.0)) -> ObjectAsset:
    """A wide handle-less cup. The rim pinch closes on the wall, not the diameter."""
    return make_simple_cup(name=name, radius=radius, height=height, wall=wall, n_wall=14,
                           handle=False, mass=mass, rgba=rgba, kind="bowl")


def make_plate(name: str = "plate", radius: float = 0.055, height: float = 0.045,
               wall: float = 0.004, mass: float = 0.22,
               rgba=(0.88, 0.88, 0.90, 1.0)) -> ObjectAsset:
    """A shallow dish. The rim is tall enough for the same top pinch as a cup."""
    return make_simple_cup(name=name, radius=radius, height=height, wall=wall, n_wall=16,
                           handle=False, mass=mass, rgba=rgba, kind="plate")
