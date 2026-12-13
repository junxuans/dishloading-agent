"""CPU stage: export a staged five-dish / two-mug scene to plain arrays for the cuTAMP baseline.

Everything cuTAMP needs is read from the MuJoCo model of the exact benchmark scene
(``DishArrangeEnv(full_loop_scene(...)); env.reset(seed, randomize=False); stage_objects(env, seed)``):

* statics: table top cuboid, oriented wire cuboids, and a rack base slab.
* movables: collision geoms triangulated and sampled into interior-offset collision spheres.
* cells (``policy.cell_bounds``), acceptance bands (``policy.ACCEPT``), robot start ``env.arm_q``,
  FR3 joint limits, hand->tcp offset, and FK validation samples.
* grasp hypotheses: the same hand-clearance-ranked grasps used in the agentic benchmark.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "out" / "baselines" / "cutamp"
SETTINGS = {"mugs": dict(n_mugs=2, n_bowls=0, n_plates=0), "full": dict(n_mugs=2, n_bowls=2, n_plates=1)}

# Collision spheres per movable kind: (number, radius in m). cuTAMP's default is 50 spheres of 5 mm for 6 cm
# blocks; our dishes are 14-20 cm, so the count is raised to keep the spacing ~2 cm (farthest-point sampled).
SPHERES = {"ndf_mug": (160, 0.008), "bowl": (160, 0.008), "plate": (140, 0.008)}
HULL_TOL = 0.003      # surface samples farther than this inside the convex hull are cavity / handle-hole faces
FRONT_ALLOW = 0.05    # the in-cell box extends this far past the open front (-x): a mug handle overhangs there


def scene_env(setting: str, seed: int):
    from ...demo_scene import full_loop_scene, stage_objects
    from ....env import DishArrangeEnv
    env = DishArrangeEnv(full_loop_scene(**SETTINGS[setting]))
    env.reset(seed=seed, randomize=False)
    stage_objects(env, seed)
    return env


def _geom_pieces(model, body_id: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Collision geoms of a body as (V, F) triangle meshes in the body frame."""
    import mujoco
    import trimesh
    from ....contracts import quat_to_mat
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        t, s = int(model.geom_type[g]), model.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            v0, nv = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            f0, nf = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            V = model.mesh_vert[v0:v0 + nv].astype(np.float64)
            F = model.mesh_face[f0:f0 + nf].astype(np.int64)
            m = trimesh.Trimesh(V, F, process=True).convex_hull   # MuJoCo collides the convex hull of a mesh
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            m = trimesh.creation.box(extents=2 * s[:3])
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            m = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=32)
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            m = trimesh.creation.capsule(radius=s[0], height=2 * s[1], count=[16, 16])
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            m = trimesh.creation.icosphere(radius=s[0], subdivisions=2)
        else:
            raise NotImplementedError(f"geom type {t} of body {body_id}")
        T = np.eye(4)
        T[:3, :3] = quat_to_mat(model.geom_quat[g])
        T[:3, 3] = model.geom_pos[g]
        m.apply_transform(T)
        out.append((np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)))
    return out


def _fps(P: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of ``n`` farthest-point samples of ``P``."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(min(n, len(P)) - 1):
        k = int(np.argmax(d))
        idx.append(k)
        d = np.minimum(d, np.linalg.norm(P - P[k], axis=1))
    return np.asarray(idx)


def object_spheres(pieces, n_spheres: int, radius: float, n_samples: int = 20000, seed: int = 0) -> np.ndarray:
    """Collision spheres (N, 4) of a dish in its object frame.

    cuTAMP samples surface points of the mesh and keeps sphere centres ON the surface
    (``utils.shapes.sample_greedy_surface_spheres``), which inflates the object by the radius; a 16 cm bowl
    would then be 17.6 cm wide and could never enter a 16.5 cm cell. Here: surface samples of the union of the
    collision pieces (points inside another piece dropped), only the outer shell (within ``HULL_TOL`` of the
    convex hull of the dish: the cavity of a bowl/plate stays empty so the inner finger of a rim pinch can be
    there, as in MuJoCo), centres moved INWARD by the radius along the face normal (the sphere touches the
    surface from inside, no inflation), farthest-point sampled to ``n_spheres``.
    """
    import trimesh
    meshes = [trimesh.Trimesh(V, F, process=True) for V, F in pieces]
    areas = np.array([m.area for m in meshes])
    counts = np.maximum(1, np.round(n_samples * areas / areas.sum())).astype(int)
    planes = []
    for m in meshes:
        h = m.convex_hull
        planes.append((h.face_normals, np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])))
    pts, nrm = [], []
    for i, (m, k) in enumerate(zip(meshes, counts)):
        p, fi = trimesh.sample.sample_surface(m, int(k), seed=seed + i)
        n = m.face_normals[fi]
        keep = np.ones(len(p), dtype=bool)
        for j, (N, d) in enumerate(planes):
            if j != i:
                keep &= ~((p @ N.T - d).max(axis=1) < -1e-4)      # strictly inside piece j: interior face
        pts.append(p[keep]); nrm.append(n[keep])
    P, Nn = np.concatenate(pts), np.concatenate(nrm)
    hull = trimesh.Trimesh(np.concatenate([V for V, _ in pieces]), process=True).convex_hull
    Hn, Hd = hull.face_normals, np.einsum("ij,ij->i", hull.face_normals, hull.triangles[:, 0])
    depth = -(P @ Hn.T - Hd).max(axis=1)                 # distance inside the hull (>= 0)
    shell = depth < HULL_TOL
    P, Nn = P[shell], Nn[shell]
    C = P - radius * Nn
    # a centre near an edge of the hull (bottom / rim circle) still pokes out of the adjacent face: keep only
    # spheres that lie inside the hull to 1 mm, so the sphere model is never larger than the dish
    C = C[(C @ Hn.T - Hd).max(axis=1) <= -radius + 1e-3]
    sel = _fps(C, n_spheres, seed)
    return np.concatenate([C[sel], np.full((len(sel), 1), radius)], axis=1).astype(np.float32)


def _rack_cuboids(env) -> Tuple[list, dict]:
    """(wire cuboids, base slab) in the world frame. Base bars (rack_bx*/rack_by*) are replaced by the slab."""
    from ....contracts import mat_to_quat
    m, d = env.model, env.data
    cfg = env.cfg.rack
    rack_bid = m.body("rack").id
    cubs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != rack_bid:
            continue
        name = m.geom(g).name
        if name.startswith("rack_bx") or name.startswith("rack_by"):
            continue
        r, hl = m.geom_size[g][0], m.geom_size[g][1]
        R = d.geom_xmat[g].reshape(3, 3)
        cubs.append(dict(name=name, dims=[2 * r, 2 * r, 2 * hl],
                         pose=[*d.geom_xpos[g].tolist(), *mat_to_quat(R).tolist()]))
    T = env.T_world_rack()
    W, L, r, zb = cfg.slot_width, cfg.length, cfg.wire_radius, cfg.base_height
    c = T[:3, :3] @ np.array([0.0, 0.0, zb]) + T[:3, 3]
    base = dict(name="rack_base", dims=[W + 2 * r, L + 2 * r, 2 * r],
                pose=[*c.tolist(), *mat_to_quat(T[:3, :3]).tolist()])
    return cubs, base


def _fk_samples(env, n: int = 32, seed: int = 0) -> dict:
    """MuJoCo FK of the FR3: hand body and tcp site at random in-range arm configurations."""
    import mujoco
    m, d = env.model, env.data
    state = env.get_state()
    lo, hi = _arm_limits(env)
    rng = np.random.default_rng(seed)
    hb, sid = m.body("hand").id, m.site("tcp").id
    qs, Th, Tt = [], [], []
    for _ in range(n):
        q = rng.uniform(lo + 0.05, hi - 0.05)
        env.set_arm_q(q)
        mujoco.mj_forward(m, d)
        A = np.eye(4); A[:3, :3] = d.xmat[hb].reshape(3, 3); A[:3, 3] = d.xpos[hb]
        B = np.eye(4); B[:3, :3] = d.site_xmat[sid].reshape(3, 3); B[:3, 3] = d.site_xpos[sid]
        qs.append(q); Th.append(A); Tt.append(B)
    env.set_state(state)
    return dict(q=np.array(qs), T_world_hand=np.array(Th), T_world_tcp=np.array(Tt))


def _arm_limits(env) -> Tuple[np.ndarray, np.ndarray]:
    from ....contracts import ARM_JOINTS
    rng = np.array([env.model.jnt_range[env.model.joint(j).id] for j in ARM_JOINTS])
    return rng[:, 0].copy(), rng[:, 1].copy()


def export_scene(setting: str, seed: int, out_dir: Path = OUT_DIR / "scenes", n_grasps: int = 4) -> Path:
    import time
    from ... import planner_tweaks, policy
    from ...agentic.checkers import Checkers
    from ...agentic.service import PLACE_Z_FOR, grasp_hypotheses
    planner_tweaks.install(task_planner=True)
    env = scene_env(setting, seed)
    ids = list(env.object_ids)
    t0 = time.perf_counter()
    checkers = Checkers(env, place_z_for=PLACE_Z_FOR)
    grasps = grasp_hypotheses(env, checkers, n=n_grasps)
    t_grasp = time.perf_counter() - t0
    cfg = env.cfg.rack
    Twr = env.T_world_rack()
    cells = []
    for k in range(cfg.n_slots):
        x0, x1, y0, y1 = policy.cell_bounds(cfg, k)
        P = np.array([[x0, y0, 0.0], [x1, y1, 0.0]]) @ Twr[:3, :3].T + Twr[:3, 3]
        lo, hi = P.min(0), P.max(0)
        cells.append([float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])])
    assert abs(cfg.yaw) < 1e-9, "cell boxes are axis aligned in the world only for a rack at yaw 0"
    cubs, base = _rack_cuboids(env)
    table_gid = env.model.geom("table_top").id
    table = dict(name="table", dims=(2 * env.model.geom_size[table_gid]).tolist(),
                 pose=[*env.data.geom_xpos[table_gid].tolist(), 1.0, 0.0, 0.0, 0.0])
    objects = {}
    for oid in ids:
        a = env.assets[oid]
        pieces = _geom_pieces(env.model, env.model.body(oid).id)
        n_sph, r_sph = SPHERES.get(a.kind, (120, 0.008))
        objects[oid] = dict(
            kind=a.kind, T_world_obj=env.T_world_obj(oid), pieces=pieces,
            spheres=object_spheres(pieces, n_sph, r_sph, seed=seed),
            band=policy.accept_band(a.kind), mode=policy.target_mode(a).name,
            nominal_tilt=policy.target_mode(a).tilt_deg,
            T_nominal_cell1=policy.rack_pose(env, oid, cell=1, x=-0.08),
            grasps=[dict(name=g.name, T_obj_tcp=np.asarray(g.T_obj_tcp, dtype=np.float64), width=float(g.width),
                         score=float(g.score)) for g in grasps[oid]],
        )
    lo, hi = _arm_limits(env)
    hb, sid = env.model.body("hand").id, env.model.site("tcp").id
    T_hand_tcp = np.linalg.inv(np.r_[np.c_[env.data.xmat[hb].reshape(3, 3), env.data.xpos[hb]], [[0, 0, 0, 1]]]) @ \
        np.r_[np.c_[env.data.site_xmat[sid].reshape(3, 3), env.data.site_xpos[sid]], [[0, 0, 0, 1]]]
    out = dict(setting=setting, seed=seed, object_ids=ids, objects=objects, table=table, rack_wires=cubs,
               rack_base=base, cells=cells, front_allow=FRONT_ALLOW, open_front_side=-1,
               q_init=env.arm_q.copy(), arm_limits=np.stack([lo, hi]), T_hand_tcp=T_hand_tcp,
               fk=_fk_samples(env, seed=seed), t_grasp=t_grasp,
               rack=dict(pos=list(cfg.pos), yaw=cfg.yaw, base_top=float(cfg.base_height + cfg.wire_radius),
                         tine_height=cfg.tine_height, rim_height=cfg.rim_height))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{setting}_seed{seed}.pkl"
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    print(f"[export {setting} seed {seed}] {len(ids)} objects, grasps "
          + ", ".join(f"{o}:{len(objects[o]['grasps'])}" for o in ids)
          + f", {len(cubs)} rack cuboids, spheres " + ", ".join(f"{o}:{len(objects[o]['spheres'])}" for o in ids)
          + f" ({t_grasp:.0f}s grasps) -> {path}")
    return path
