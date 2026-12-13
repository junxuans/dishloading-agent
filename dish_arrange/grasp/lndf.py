"""Local NDF grasps for utensils of new shapes and sizes.

Pipeline
--------
1. **Demonstrations** (``record_demo``): a rim pinch on a training utensil, stored in
   the LNDF demo format (``obj_pcd_ori``, ``obj_pose_world``, ``ee_pose_world``,
   ``gripper_pts_uniform``). ``scripts/lndf_utensils.py demos`` records them and keeps
   only the ones that physically lift the object.
2. **Size normalization.** The pretrained LNDF network (ShapeNet mugs, frozen) only
   transfers well when objects have a similar size. Every demo and every target cloud is
   scaled about its centroid to the same bounding radius ``REF_RADIUS`` before the network
   sees it. The gripper (query points) is not scaled, so the predicted TCP position is
   mapped back by the inverse scaling; its orientation is unchanged.
3. **Optimization** (``predict``): ``LNDF/predict_batch.py`` runs in the LNDF Python 3.10
   environment with several random starts and returns every start's pose and loss.
4. **Candidates** (``lndf_grasps``): starts whose gripper points up, or whose TCP is not
   on the object surface, are dropped; the rest are de-duplicated and ranked by LNDF
   loss. Each becomes a contract ``Grasp`` in the object frame.

The demonstration category (cup / mug / bowl / plate) is assumed known, as from a
detector label; ``demo_category="all"`` conditions on every demo instead.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import GRIPPER_OPEN, Grasp

ROOT = Path(__file__).resolve().parents[2]
LNDF_DIR = ROOT / "LNDF"
LNDF_PYTHON = LNDF_DIR / ".venv/bin/python"
WEIGHTS = LNDF_DIR / "weights/lndf_weights.pth"
DATA = ROOT / "outputs/lndf_utensils"
DEMO_DIR = DATA / "demos"
CACHE_DIR = DATA / "cache"

REF_RADIUS = 0.07          # every cloud is scaled to this bounding radius (m) before LNDF
N_CLOUD = 2048
# Query points: a box around the finger pads, in the TCP frame (as in the mug demos).
QUERY = ((np.random.default_rng(0).random((1000, 3)) - 0.5) * np.array((0.06, 0.09, 0.06))
         + np.array((0.0, 0.0, -0.01))).astype(np.float32)


@dataclass
class Candidate:
    T_obj_tcp: np.ndarray
    loss: float
    start: int
    label: str = ""
    surface_dist: float = 0.0


def _xyzw(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()].astype(np.float64)


def _identity_pose():
    return np.array([0, 0, 0, 0, 0, 0, 1.0])


def normalize(world_pts: np.ndarray):
    """(center, factor) that scales the cloud about its centroid to ``REF_RADIUS``."""
    center = world_pts.mean(0)
    radius = float(np.linalg.norm(world_pts - center, axis=1).max())
    return center, REF_RADIUS / radius


def _scale_cloud(pts, center, factor):
    return (center + factor * (pts - center)).astype(np.float32)


def _scale_pose(T, center, factor):
    T = np.array(T, dtype=np.float64)
    T[:3, 3] = center + factor * (T[:3, 3] - center)
    return T


# How point clouds are observed. "gt": simulator surface samples (full, noise-free).
# "depth": segmented depth images from the listed cameras, fused, plus Gaussian noise.
# lndf_grasps' refinement (denoise, wall centring, finger clearance, extra rounds, side approaches
# for fallen dishes). ``improved=False`` reproduces the plain pipeline.
IMPROVED = True
OBSERVATION = {"mode": "gt", "cameras": ("front", "side"), "noise": 0.0015, "seed": 0}


def set_observation(mode: str = "gt", cameras=("front", "side"), noise: float = 0.0015, seed: int = 0):
    OBSERVATION.update(mode=mode, cameras=tuple(cameras), noise=float(noise), seed=int(seed))


def observed_cloud(env, object_id: str, n: int = N_CLOUD) -> np.ndarray:
    """World-frame point cloud of the object, as configured by ``set_observation``."""
    if OBSERVATION["mode"] == "depth":
        parts = []
        for cam in OBSERVATION["cameras"]:
            clouds = env.depth_point_cloud(cam)
            if clouds is None:
                raise RuntimeError("depth observation needs rendering (GL)")
            parts.append(clouds[object_id])
        pts = np.concatenate(parts).astype(np.float64)
        rng = np.random.default_rng(OBSERVATION["seed"])
        pts = pts + rng.normal(0.0, OBSERVATION["noise"], pts.shape)
        if len(pts) < 50:
            raise RuntimeError(f"{object_id}: only {len(pts)} depth points visible")
    else:
        pts = env.get_point_cloud(object_id, frame="world")
    if len(pts) > n:
        idx = np.random.default_rng(0).choice(len(pts), n, replace=False)
        pts = pts[idx]
    return np.asarray(pts, dtype=np.float64)


def record_demo(env, object_id: str, T_obj_tcp: np.ndarray, path: Path, shape_id: str,
                *, normalize_cloud: bool = True) -> Path:
    """Save a demo in the utensil convention or in physical coordinates for manual LNDF."""
    T_world_obj = env.T_world_obj(object_id)
    T_world_tcp = T_world_obj @ T_obj_tcp
    if normalize_cloud:
        world = observed_cloud(env, object_id)
        center, scale = normalize(world)
        points = _scale_cloud(world, center, scale)
        obj_pose = _identity_pose()
        tcp_pose = _xyzw(_scale_pose(T_world_tcp, center, scale))
    else:
        points = env.get_point_cloud(object_id, frame="object")
        obj_pose = _xyzw(T_world_obj)
        tcp_pose = _xyzw(T_world_tcp)
        scale = env.assets[object_id].meta.get("scale", 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        obj_pcd_ori=points,
        obj_pose_world=obj_pose,
        ee_pose_world=tcp_pose,
        gripper_pts_uniform=QUERY.copy(),
        shapenet_id=np.asarray(shape_id),
        mesh_scale=np.asarray(scale),
    )
    return path


def demo_files(category: str) -> List[Path]:
    if category == "all":
        return sorted(DEMO_DIR.glob("*/grasp_demo_*.npz"))
    return sorted((DEMO_DIR / category).glob("grasp_demo_*.npz"))


def _run(jobs, threads=None):
    import os
    threads = threads or int(os.environ.get("LNDF_THREADS", 6))
    if not LNDF_PYTHON.exists():
        raise RuntimeError(f"LNDF environment missing: {LNDF_PYTHON} (see LNDF/README.md)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    spec = CACHE_DIR / f"job_{jobs[0]['key']}_{os.getpid()}.json"
    spec.write_text(json.dumps({"weights": str(WEIGHTS), "threads": threads, "jobs": jobs}))
    proc = subprocess.run([str(LNDF_PYTHON), str(LNDF_DIR / "predict_batch.py"), str(spec)],
                          capture_output=True, text=True)
    spec.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"LNDF failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")


def predict(env, object_id: str, demo_category: Optional[str] = None, starts: int = 12,
            iterations: int = 300, seed: int = 0, queries: int = 256,
            normalize_cloud: bool = True, denoise: bool = False) -> List[Candidate]:
    """Return every optimized start in the physical object frame.

    normalize_cloud=False uses physical-size target points with no inverse scaling;
    the selected demo directory must then contain original physical-size demos.
    The default preserves the normalized utensil pipeline.
    """
    asset = env.assets[object_id]
    category = demo_category or asset.meta.get("category", "mug")
    demos = demo_files(category)
    if not demos:
        raise RuntimeError(f"no LNDF demonstrations for {category!r} in {DEMO_DIR}; run "
                           "`python scripts/lndf_utensils.py demos` first")
    world = observed_cloud(env, object_id)
    if denoise and OBSERVATION["mode"] == "depth":
        world = maybe_denoise(world)
    center, factor = normalize(world) if normalize_cloud else (np.zeros(3), 1.0)
    h = hashlib.sha1()
    h.update(np.round(world, 4).tobytes())
    h.update(json.dumps([str(p) for p in demos] + [p.stat().st_mtime for p in demos]).encode())
    h.update(f"{starts}/{iterations}/{seed}/{queries}/{REF_RADIUS}/{OBSERVATION}/{normalize_cloud}".encode())
    key = h.hexdigest()[:16]
    out = CACHE_DIR / f"{key}.npz"
    if not out.exists():
        # Process-unique temporaries and an atomic rename: parallel evaluation runs can ask for
        # the same prediction at the same time.
        import os
        tag = f"{key}_{os.getpid()}"
        target = CACHE_DIR / f"target_{tag}.npz"
        tmp_out = CACHE_DIR / f"pred_{tag}.npz"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, obj_pcd_ori=(_scale_cloud(world, center, factor) if normalize_cloud
                                               else world.astype(np.float32)),
                            obj_pose_world=_identity_pose())
        _run([dict(key=tag, demos=[str(p) for p in demos], target=str(target), output=str(tmp_out),
                   starts=starts, iterations=iterations, queries=queries, seed=seed)])
        target.unlink(missing_ok=True)
        os.replace(tmp_out, out)
    with np.load(out) as data:
        transforms, losses = data["candidates"], data["losses"]
    T_obj_world = np.linalg.inv(env.T_world_obj(object_id))
    from ..utensils import classify_grasp

    found = []
    for i, (T, loss) in enumerate(zip(transforms, losses)):
        T_world_tcp = (_scale_pose(T, center, 1.0 / factor) if normalize_cloud
                       else np.array(T, dtype=np.float64, copy=True))
        T_world_tcp[:3, :3] = _orthonormal(T_world_tcp[:3, :3])
        T_obj_tcp = T_obj_world @ T_world_tcp
        dist = float(np.min(np.linalg.norm(world - T_world_tcp[:3, 3], axis=1)))
        label = classify_grasp(asset, T_obj_tcp) if "category" in asset.meta else ""
        found.append(Candidate(T_obj_tcp=T_obj_tcp, loss=float(loss), start=i, label=label, surface_dist=dist))
    return found


def _orthonormal(R):
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def _same(a: np.ndarray, b: np.ndarray, pos_tol=0.012, ang_tol_deg=20.0) -> bool:
    if np.linalg.norm(a[:3, 3] - b[:3, 3]) > pos_tol:
        return False
    R = a[:3, :3].T @ b[:3, :3]
    # The pinch is symmetric under a 180 degree roll about the approach axis.
    flip = np.diag([-1.0, -1.0, 1.0])
    ang = min(np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))) for M in (R, R @ flip))
    return ang < ang_tol_deg


# --------------------------------------------------------------------------- refinement
# Finger pads (fr3_hand.xml): 17 x 8 x 17 mm boxes centred on the TCP, inner face at +-opening
# along the closing axis y. The finger bodies continue back toward the hand (-z in the TCP frame).
PAD_HALF_X, PAD_HALF_Z, PAD_THICK = 0.0085, 0.0085, 0.008
FINGER_BACK = 0.045                 # finger length behind the pad centre that must stay clear
APPROACH_SWEEP = 0.06               # the pads also sweep this far along the approach before closing


def denoise_cloud(pts: np.ndarray, k: int = 24) -> np.ndarray:
    """Statistical outlier removal + projection of every point onto its neighbours' PCA plane.

    Depth noise smears a thin wall into a thick, fuzzy shell and LNDF's descriptors stop matching
    the (clean) demonstrations; this restores a thin surface. Clean clouds barely change.
    """
    from scipy.spatial import cKDTree
    d, i = cKDTree(pts).query(pts, k)
    nb = pts[i]
    mu = nb.mean(1)
    X = nb - mu[:, None]
    _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
    normal = v[:, :, 0]
    out = pts - ((pts - mu) * normal).sum(1)[:, None] * normal
    md = d[:, 1:].mean(1)
    return out[md < md.mean() + 2.0 * md.std()]


DENOISE_ABOVE = 0.0022      # estimated depth noise (m) above which the target cloud is denoised


def noise_level(pts: np.ndarray, k: int = 24) -> float:
    """Median spread (m) of points about their neighbours' best-fit plane: ~1.5 mm for our clean depth
    clouds, 2.6-3.8 mm with 4-6 mm sensor noise."""
    from scipy.spatial import cKDTree
    _, i = cKDTree(pts).query(pts, k)
    X = pts[i] - pts[i].mean(1)[:, None]
    w = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", X, X) / k)
    return float(np.median(np.sqrt(np.maximum(w[:, 0], 0.0))))


def maybe_denoise(pts: np.ndarray) -> np.ndarray:
    """Denoise only noisy clouds: on a clean (especially single-view) cloud the projection removes
    detail LNDF's descriptors use, and its predictions get worse."""
    return denoise_cloud(pts) if noise_level(pts) > DENOISE_ABOVE else pts


def scene_points(env, object_id: str) -> np.ndarray:
    """Observed points of everything else (other dishes, rack), same cameras and noise as the target."""
    if OBSERVATION["mode"] == "depth":
        parts = []
        for cam in OBSERVATION["cameras"]:
            clouds = env.depth_point_cloud(cam) or {}
            parts += [p for k, p in clouds.items() if k != object_id and len(p)]
        if not parts:
            return np.zeros((0, 3))
        pts = np.concatenate(parts).astype(np.float64)
        rng = np.random.default_rng(OBSERVATION["seed"] + 1)
        return pts + rng.normal(0.0, OBSERVATION["noise"], pts.shape)
    parts = [env.get_point_cloud(o, frame="world") for o in env.object_ids if o != object_id]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def refine_grasp(T_world_tcp: np.ndarray, target: np.ndarray, others: np.ndarray, opening: float,
                 max_shift: float = 0.008, tol_pts: int = 3):
    """Centre the observed wall between the pads, then check the fingers' swept volume is free.

    Returns (T_refined, clear, shift_m). Along the closing axis, the target points inside the pad
    footprint are split into clusters at 8 mm gaps; the cluster nearest the TCP is the wall to pinch
    and the TCP moves onto its middle when both faces are visible (one face: no shift, LNDF's estimate
    of the mid-surface is kept). ``clear``:
    at most ``tol_pts`` observed points (target or other objects) inside either finger, from
    ``APPROACH_SWEEP`` above the grasp down to the pad's far edge.
    """
    T = T_world_tcp.copy()
    R, p = T[:3, :3], T[:3, 3]
    loc = (target - p) @ R
    slab = loc[(np.abs(loc[:, 0]) < PAD_HALF_X) & (np.abs(loc[:, 2]) < PAD_HALF_Z) & (np.abs(loc[:, 1]) < 0.025), 1]
    shift = 0.0
    if len(slab) >= 5:
        ys = np.sort(slab)
        # Split at gaps wider than any wall: the two faces of one wall (5 mm apart, nothing between
        # them in the cloud) must stay one cluster.
        cuts = np.where(np.diff(ys) > 0.008)[0] + 1
        clusters = np.split(ys, cuts)
        wall = min(clusters, key=lambda c: abs(np.median(c)))
        mid = 0.5 * (wall[0] + wall[-1])
        if wall[-1] - wall[0] > 0.0025 and abs(mid) < max_shift:      # both faces seen
            shift = float(mid)
            T[:3, 3] = p + shift * R[:, 1]
    pts = np.concatenate([target, others]) if len(others) else target
    loc = (pts - T[:3, 3]) @ R
    inside = ((np.abs(loc[:, 0]) < PAD_HALF_X + 0.002)
              & (loc[:, 2] < PAD_HALF_Z) & (loc[:, 2] > -(FINGER_BACK + APPROACH_SWEEP))
              & (np.abs(loc[:, 1]) > opening) & (np.abs(loc[:, 1]) < opening + PAD_THICK))
    return T, int(inside.sum()) <= tol_pts, shift


def lndf_grasps(env, object_id: str, n: int = 8, seed: int = 0, starts: int = 12, iterations: int = 300,
                demo_category: Optional[str] = None, max_surface_dist: float = 0.015,
                max_approach_up: float = -0.3, exclude: Optional[List[np.ndarray]] = None,
                keep_all: bool = False, improved: Optional[bool] = None,
                rounds: int = 3, min_clear: int = 2) -> List[Grasp]:
    """LNDF grasp candidates for the object at its current pose, best (lowest loss) first.

    Kept: TCP within ``max_surface_dist`` of the cloud and the approach axis pointing down
    in the world (z component <= ``max_approach_up``). ``exclude`` drops candidates close
    to grasps that already failed. Each ``Grasp.name`` is ``lndf_s<seed>_<start>_<label>``.

    ``improved`` (default ``IMPROVED``) adds, all from the observed clouds:
      * a denoised target cloud (``denoise_cloud``) when the depth cloud is noisy (``maybe_denoise``);
      * ``refine_grasp``: the wall centred between the pads, and candidates whose fingers would
        sweep through observed points (the dish itself, neighbours, the rack) moved to the end;
      * further LNDF rounds (new seeds, up to ``rounds``) while fewer than ``min_clear`` clear
        candidates exist;
      * side approaches (up to 0.2 upward) when the dish lies tilted more than 50 degrees, where
        its rim faces sideways.
    """
    improved = IMPROVED if improved is None else improved
    asset = env.assets[object_id]
    if "category" in asset.meta:
        from ..utensils import pre_grasp_width
        width = pre_grasp_width(asset)
    else:
        width = GRIPPER_OPEN
    T_world_obj = env.T_world_obj(object_id)
    if improved and T_world_obj[2, 2] < np.cos(np.radians(50)):
        max_approach_up = max(max_approach_up, 0.2)
    target = others = None
    if improved:
        target = observed_cloud(env, object_id)
        if OBSERVATION["mode"] == "depth":
            target = maybe_denoise(target)
        others = scene_points(env, object_id)
    kept: List[Candidate] = []
    clear_flags: List[bool] = []
    for r in range(rounds if improved else 1):
        cands = predict(env, object_id, demo_category=demo_category, starts=starts,
                        iterations=iterations, seed=seed + 1000 * r, denoise=improved)
        for c in sorted(cands, key=lambda c: c.loss):
            up = float((T_world_obj @ c.T_obj_tcp)[2, 2])
            if not keep_all and (c.surface_dist > max_surface_dist or up > max_approach_up):
                continue
            clear = True
            if improved:
                T_ref, clear, _ = refine_grasp(T_world_obj @ c.T_obj_tcp, target, others, width)
                c.T_obj_tcp = np.linalg.inv(T_world_obj) @ T_ref
            if any(_same(c.T_obj_tcp, k.T_obj_tcp) for k in kept):
                continue
            if exclude and any(_same(c.T_obj_tcp, e) for e in exclude):
                continue
            kept.append(c)
            clear_flags.append(clear)
        if sum(clear_flags) >= min_clear:
            break
    if improved:                         # clear candidates first, each group in loss order
        order = sorted(range(len(kept)), key=lambda i: (not clear_flags[i], kept[i].loss))
        kept = [kept[i] for i in order]
    out = []
    for c in kept[:n]:
        approach = c.T_obj_tcp[:3, 2].copy()
        out.append(Grasp(object_id=object_id, T_obj_tcp=c.T_obj_tcp, width=width,
                         approach_dir_obj=approach, score=-c.loss,
                         name=f"lndf_s{seed}_{c.start}_{c.label or 'grasp'}"))
    return out
