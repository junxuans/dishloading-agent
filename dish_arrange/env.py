"""DishArrangeEnv: the shared MuJoCo environment.

Responsibilities (Week 1 contract):
  * build / compile the scene from a SceneConfig
  * reset() with randomized object poses on the table, robot at home
  * step() with arm joint targets + gripper width (position-servo control)
  * get_state()/set_state() so the coordinator can replan from intermediate states
  * object poses, TCP pose, per-object point clouds, rack slot targets
  * contact classification (forbidden collisions, support, stability)
  * optional rendering when a GL backend is available (EGL on GPU nodes)
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import os
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .assets import ObjectAsset
from .contracts import (ARM_JOINTS, GRIPPER_ACTUATOR, GRIPPER_JOINTS, GRIPPER_OPEN, HOME_Q,
                        ROBOT_ARM_BODIES, ROBOT_FINGER_BODIES, TCP_SITE, euler_xyz_to_quat,
                        mat_to_pose, pose_to_mat, quat_to_mat)
from .rack import slot_target_poses
from .scene import SceneConfig, build_scene_xml, save_scene_xml


class DishArrangeEnv:
    def __init__(self, cfg: Optional[SceneConfig] = None, control_dt: float = 0.02,
                 seed: int = 0, render_size: Tuple[int, int] = (480, 640),
                 gravity_compensation: bool = True):
        self.cfg = cfg or SceneConfig()
        self.gravity_compensation = gravity_compensation
        self.assets: Dict[str, ObjectAsset] = {o.object_id: o.load_asset() for o in self.cfg.objects}
        self.xml = build_scene_xml(self.cfg, self.assets)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.object_ids: List[str] = [o.object_id for o in self.cfg.objects]
        self.n_substeps = max(1, int(round(control_dt / self.model.opt.timestep)))
        self.control_dt = self.n_substeps * self.model.opt.timestep
        self.rng = np.random.default_rng(seed)
        self._render_size = render_size
        self._renderer = None
        self._render_failed = False

        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self._grip_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in GRIPPER_JOINTS])
        self._arm_act = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self._grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self._tcp_sid = m.site(TCP_SITE).id
        self._obj_jnt = {o: m.joint(f"{o}_joint").id for o in self.object_ids}
        self._obj_body = {o: m.body(o).id for o in self.object_ids}
        self._rack_bid = m.body("rack").id
        self._table_gid = m.geom("table_top").id
        self._arm_bids = {m.body(b).id for b in ROBOT_ARM_BODIES}
        self._finger_bids = {m.body(b).id for b in ROBOT_FINGER_BODIES}
        self.reset(randomize=False)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: Optional[int] = None, randomize: bool = True,
              object_poses: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
              settle_steps: int = 300) -> dict:
        """Reset robot to home and objects to random (or given) resting poses on the table."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.set_arm_q(HOME_Q)
        self.set_gripper(GRIPPER_OPEN)
        poses = object_poses if object_poses is not None else (
            self.sample_spawn_poses() if randomize else self.default_spawn_poses())
        for oid, (pos, quat) in poses.items():
            self.set_object_pose(oid, pos, quat)
        mujoco.mj_forward(self.model, self.data)
        self.settle(settle_steps)
        return self.get_obs()

    def _physics_step(self):
        if self.gravity_compensation:
            # Cancel gravity/Coriolis on the arm so the position servos have no
            # steady-state droop (the real FR3 controller does this internally).
            self.data.qfrc_applied[self._arm_dadr] = self.data.qfrc_bias[self._arm_dadr]
        mujoco.mj_step(self.model, self.data)

    def settle(self, n_steps: int = 300):
        """Step physics holding the current control targets (lets objects come to rest)."""
        for _ in range(n_steps):
            self._physics_step()
        mujoco.mj_forward(self.model, self.data)   # make poses/contacts current with qpos

    def default_spawn_poses(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        x0, x1, y0, y1 = self.cfg.spawn_region
        n = len(self.object_ids)
        poses = {}
        for i, oid in enumerate(self.object_ids):
            y = y0 + (y1 - y0) * (i + 0.5) / n
            poses[oid] = (np.array([(x0 + x1) / 2, y, 0.002]), np.array([1.0, 0, 0, 0]))
        return poses

    def _footprint(self, object_id: str, n: int = 400) -> np.ndarray:
        """Cached xy surface samples of an object in its own frame (for overlap tests)."""
        if not hasattr(self, "_fp_cache"):
            self._fp_cache = {}
        if object_id not in self._fp_cache:
            pts = self.assets[object_id].surface_points[:, :2]
            idx = np.random.default_rng(0).choice(len(pts), min(n, len(pts)), replace=False)
            self._fp_cache[object_id] = pts[idx].astype(np.float64)
        return self._fp_cache[object_id]

    def sample_spawn_poses(self, max_tries: int = 2000) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Rejection-sample non-overlapping upright poses in the spawn region.

        Overlap is tested on the yaw-rotated xy footprints (surface samples), so
        handles may interleave; the clearance is `cfg.spawn_min_gap`.
        """
        from scipy.spatial import cKDTree
        x0, x1, y0, y1 = self.cfg.spawn_region
        yaw0, yaw1 = self.cfg.spawn_yaw_range
        placed_trees: List[cKDTree] = []
        poses = {}
        for oid in self.object_ids:
            fp = self._footprint(oid)
            r_body = np.percentile(np.linalg.norm(fp, axis=1), 50)   # keep the body inside the region
            for _ in range(max_tries):
                p = np.array([self.rng.uniform(x0 + r_body, x1 - r_body), self.rng.uniform(y0 + r_body, y1 - r_body)])
                yaw = self.rng.uniform(yaw0, yaw1)
                c, s_ = np.cos(yaw), np.sin(yaw)
                world_fp = fp @ np.array([[c, s_], [-s_, c]]) + p     # rows: (x, y) rotated by yaw
                if np.any(world_fp[:, 0] < x0) or np.any(world_fp[:, 0] > x1) or \
                   np.any(world_fp[:, 1] < y0) or np.any(world_fp[:, 1] > y1):
                    continue
                if all(t.query(world_fp)[0].min() > self.cfg.spawn_min_gap for t in placed_trees):
                    break
            else:
                raise RuntimeError(f"could not place {oid} in spawn region without overlap")
            placed_trees.append(cKDTree(world_fp))
            poses[oid] = (np.array([p[0], p[1], 0.002]), euler_xyz_to_quat(0, 0, yaw))
        return poses

    # ------------------------------------------------------------------ control
    def step(self, arm_q: Optional[Sequence[float]] = None, gripper: Optional[float] = None,
             n_substeps: Optional[int] = None) -> dict:
        """Set position targets (arm joint angles, per-finger opening) and advance one control step."""
        if arm_q is not None:
            self.data.ctrl[self._arm_act] = np.asarray(arm_q, dtype=np.float64)
        if gripper is not None:
            self.data.ctrl[self._grip_act] = float(np.clip(gripper, 0.0, GRIPPER_OPEN))
        for _ in range(n_substeps or self.n_substeps):
            self._physics_step()
        mujoco.mj_forward(self.model, self.data)   # make poses/contacts current with qpos
        return self.get_obs()

    def follow_trajectory(self, joint_traj: np.ndarray, gripper_cmds: Optional[np.ndarray] = None,
                          steps_per_waypoint: int = 1) -> dict:
        """Track a (T,7) joint trajectory with the position servos."""
        for t, q in enumerate(joint_traj):
            g = None if gripper_cmds is None else gripper_cmds[t]
            for _ in range(steps_per_waypoint):
                obs = self.step(q, g)
        return obs

    def move_to(self, arm_q: Sequence[float], gripper: Optional[float] = None, max_steps: int = 200,
                tol: float = 2e-3, max_joint_vel: float = 1.0, settle_steps: int = 20) -> bool:
        """Move the arm to a joint target along a smooth joint-space interpolation.

        The path from the current joints to the target is time-scaled so no joint
        exceeds `max_joint_vel` (rad/s) with a smoothstep velocity profile, then the
        servos hold the target for up to `max_steps` control steps until within tol.
        Returns True when converged.
        """
        q0 = self.arm_q
        q1 = np.asarray(arm_q, dtype=np.float64)
        dq = np.max(np.abs(q1 - q0))
        n = int(np.ceil(dq / max_joint_vel / self.control_dt))
        for k in range(1, n + 1):
            a = k / n
            a = a * a * (3 - 2 * a)          # smoothstep
            self.step(q0 + a * (q1 - q0), gripper)
        for _ in range(max_steps):
            self.step(q1, gripper)
            if np.max(np.abs(self.arm_q - q1)) < tol:
                for _ in range(settle_steps):
                    self.step(q1, gripper)
                return True
        return False

    def set_arm_q(self, q: Sequence[float]):
        """Teleport the arm (and set the servo targets accordingly)."""
        q = np.asarray(q, dtype=np.float64)
        self.data.qpos[self._arm_qadr] = q
        self.data.qvel[self._arm_dadr] = 0.0
        self.data.ctrl[self._arm_act] = q
        mujoco.mj_forward(self.model, self.data)

    def set_gripper(self, width: float):
        width = float(np.clip(width, 0.0, GRIPPER_OPEN))
        self.data.qpos[self._grip_qadr] = width
        self.data.ctrl[self._grip_act] = width
        mujoco.mj_forward(self.model, self.data)

    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self._arm_qadr].copy()

    @property
    def gripper_width(self) -> float:
        """Per-finger opening (meters). Total jaw width is 2x."""
        return float(self.data.qpos[self._grip_qadr].mean())

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        d = self.data
        return dict(time=d.time, qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(),
                    act=d.act.copy(), qacc_warmstart=d.qacc_warmstart.copy())

    def set_state(self, state: dict):
        d = self.data
        d.time = state["time"]
        d.qpos[:] = state["qpos"]
        d.qvel[:] = state["qvel"]
        d.ctrl[:] = state["ctrl"]
        d.act[:] = state["act"]
        d.qacc_warmstart[:] = state["qacc_warmstart"]
        mujoco.mj_forward(self.model, self.data)

    def set_object_pose(self, object_id: str, pos, quat=(1.0, 0.0, 0.0, 0.0), zero_vel: bool = True):
        j = self._obj_jnt[object_id]
        a, v = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat / np.linalg.norm(quat)
        if zero_vel:
            self.data.qvel[v:v + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_object_T(self, object_id: str, T_world_obj: np.ndarray):
        p, q = mat_to_pose(T_world_obj)
        self.set_object_pose(object_id, p, q)

    def get_object_pose(self, object_id: str) -> Tuple[np.ndarray, np.ndarray]:
        b = self._obj_body[object_id]
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def get_object_poses(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        return {o: self.get_object_pose(o) for o in self.object_ids}

    def T_world_obj(self, object_id: str) -> np.ndarray:
        return pose_to_mat(*self.get_object_pose(object_id))

    def get_tcp_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[self._tcp_sid])
        return self.data.site_xpos[self._tcp_sid].copy(), q

    def T_world_tcp(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self._tcp_sid].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self._tcp_sid]
        return T

    def T_world_rack(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self._rack_bid].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self._rack_bid]
        return T

    # ------------------------------------------------------------------ observations
    def get_obs(self) -> dict:
        tcp_p, tcp_q = self.get_tcp_pose()
        return dict(
            time=self.data.time,
            arm_q=self.arm_q,
            arm_qvel=self.data.qvel[self._arm_dadr].copy(),
            gripper_width=self.gripper_width,
            tcp_pos=tcp_p, tcp_quat=tcp_q,
            object_poses=self.get_object_poses(),
            object_vel={o: self.object_velocity(o) for o in self.object_ids},
        )

    def object_velocity(self, object_id: str) -> np.ndarray:
        v = self.model.jnt_dofadr[self._obj_jnt[object_id]]
        return self.data.qvel[v:v + 6].copy()

    def get_point_cloud(self, object_id: str, n: Optional[int] = None, frame: str = "world") -> np.ndarray:
        """Ground-truth surface samples of an object (no occlusion), (N,3) float32."""
        pts = self.assets[object_id].surface_points
        if n is not None and n < len(pts):
            pts = pts[self.rng.choice(len(pts), n, replace=False)]
        if frame == "object":
            return pts.copy()
        T = self.T_world_obj(object_id)
        return (pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32)

    def get_rack_point_cloud(self, n: int = 4096, frame: str = "world") -> np.ndarray:
        """Surface samples of the rack wires (analytic, from the cylinder geoms)."""
        m, d = self.model, self.data
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self._rack_bid]
        lengths = np.array([2 * m.geom_size[g][1] for g in gids])
        counts = np.maximum(1, (n * lengths / lengths.sum()).astype(int))
        out = []
        for g, c in zip(gids, counts):
            r, h = m.geom_size[g][0], m.geom_size[g][1]
            th = self.rng.uniform(0, 2 * np.pi, c)
            z = self.rng.uniform(-h, h, c)
            local = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
            out.append(local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        pts = np.concatenate(out).astype(np.float32)
        if frame == "rack":
            T = np.linalg.inv(self.T_world_rack())
            pts = (pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        return pts

    def rack_slot_poses(self, object_id: str, orientation: str = "upright", yaw_in_rack: float = 0.0
                        ) -> Dict[str, np.ndarray]:
        """World-frame 4x4 target poses for this object in each rack slot."""
        return slot_target_poses(self.cfg.rack, self.assets[object_id].height, orientation, yaw_in_rack)

    # ------------------------------------------------------------------ contacts
    def _body_kind(self, bid: int) -> str:
        if bid in self._arm_bids:
            return "arm"
        if bid in self._finger_bids:
            return "finger"
        if bid == self._rack_bid:
            return "rack"
        if bid == 0:
            return "world"
        name = self.model.body(bid).name
        return "object" if name in self._obj_body else "other"

    def get_contacts(self) -> List[dict]:
        m, d = self.model, self.data
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            k1, k2 = self._body_kind(b1), self._body_kind(b2)
            if c.geom1 == self._table_gid:
                k1 = "table"
            if c.geom2 == self._table_gid:
                k2 = "table"
            out.append(dict(geom1=m.geom(c.geom1).name, geom2=m.geom(c.geom2).name,
                            body1=m.body(b1).name, body2=m.body(b2).name,
                            kind=tuple(sorted((k1, k2))), dist=c.dist))
        return out

    def forbidden_contacts(self, held_object: Optional[str] = None, strict: bool = False) -> List[dict]:
        """Contacts that count as failures.

        Allowed: fingers on the named held object, and a mug resting on the table, the
        rack, or another mug. Forbidden: the arm or palm touching anything, fingers
        touching the table, rack, world, or an ``obstacle_*`` body, fingers on a mug
        that is not ``held_object``, and the held object touching an ``obstacle_*`` body,
        another object, or the rack (a carried object may not sweep through what is already
        placed; it may still touch the table, which the lift off the table starts from).
        ``strict`` additionally forbids fingers touching any object (for motions that are
        not the grasp itself, e.g. the approach to the pre-grasp pose).
        """
        bad = []
        for c in self.get_contacts():
            k = c["kind"]
            bodies = (c["body1"], c["body2"])
            hits_obstacle = any(b.startswith("obstacle_") for b in bodies)
            if "arm" in k and held_object is not None and held_object in bodies and "hand" in bodies:
                continue  # the palm resting against the object it is holding is fine
            if "arm" in k or (hits_obstacle and "finger" in k):
                bad.append(c)
            elif k in (("finger", "rack"), ("finger", "table"), ("finger", "world")):
                bad.append(c)
            elif k == ("finger", "object") and held_object is not None and held_object not in bodies:
                bad.append(c)
            elif k == ("finger", "object") and strict and held_object is None:
                bad.append(c)
            elif held_object and held_object in bodies and hits_obstacle:
                bad.append(c)
            elif held_object and held_object in bodies and (k == ("object", "object") or "rack" in k):
                bad.append(c)
        return bad

    # Planning-time clearance. MuJoCo reports a contact when the distance is below the
    # geoms' margin, so raising the robot geoms' margin during a collision query makes
    # near misses visible as contacts with positive ``dist``. ``contact_threshold`` is the
    # distance at or below which planners should treat a contact as a collision.
    collision_margin: float = 0.0

    def contact_threshold(self) -> float:
        return max(1e-3, self.collision_margin - 1e-3)

    def _robot_collision_gids(self, extra_bodies=()) -> np.ndarray:
        m = self.model
        bids = set(self._arm_bids) | set(self._finger_bids) | {self._obj_body[b] for b in extra_bodies}
        return np.array([g for g in range(m.ngeom)
                         if m.geom_bodyid[g] in bids and (m.geom_contype[g] or m.geom_conaffinity[g])], dtype=int)

    @contextmanager
    def collision_margin_ctx(self, margin: float, extra_bodies=()):
        """Temporarily require ``margin`` clearance between the robot (and ``extra_bodies``, e.g.
        the carried object) and everything else. Planning only."""
        gids = self._robot_collision_gids(extra_bodies)
        old = self.model.geom_margin[gids].copy()
        self.model.geom_margin[gids] = margin
        prev = self.collision_margin
        self.collision_margin = margin
        try:
            yield
        finally:
            self.model.geom_margin[gids] = old
            self.collision_margin = prev
            mujoco.mj_forward(self.model, self.data)

    def object_supports(self, object_id: str) -> List[str]:
        """What the object is currently touching: subset of {table, rack, finger, object, arm}."""
        s = set()
        for c in self.get_contacts():
            if object_id in (c["body1"], c["body2"]):
                kinds = [kk for kk in c["kind"] if kk != "object"] or ["object"]
                s.add(kinds[0])
        return sorted(s)

    def check_stability(self, object_ids: Optional[Sequence[str]] = None, n_steps: int = 500,
                        pos_tol: float = 0.01, rot_tol_deg: float = 10.0) -> Dict[str, dict]:
        """Simulate forward from the current state and report whether objects stay put.

        Restores the state afterwards. Reports displacement and whether the object
        stayed within the tolerances (dropped/tipped objects fail).
        """
        object_ids = object_ids or self.object_ids
        state = self.get_state()
        before = {o: self.get_object_pose(o) for o in object_ids}
        self.settle(n_steps)
        report = {}
        for o in object_ids:
            p0, q0 = before[o]
            p1, q1 = self.get_object_pose(o)
            dpos = float(np.linalg.norm(p1 - p0))
            R = quat_to_mat(q0).T @ quat_to_mat(q1)
            ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            report[o] = dict(dpos=dpos, dang_deg=ang, stable=(dpos < pos_tol and ang < rot_tol_deg),
                             supports=self.object_supports(o))
        self.set_state(state)
        return report

    # ------------------------------------------------------------------ rendering
    def render(self, camera: str = "front", depth: bool = False, segmentation: bool = False):
        """RGB (H,W,3) uint8, or depth (H,W) float32, or segmentation (H,W,2). None if no GL."""
        if self._render_failed:
            return None
        try:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, *self._render_size)
        except Exception as e:  # noqa: BLE001
            self._render_failed = True
            print(f"[env] rendering unavailable ({type(e).__name__}: {e}); set MUJOCO_GL=egl on a GPU node")
            return None
        r = self._renderer
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        if depth:
            r.enable_depth_rendering()
        if segmentation:
            r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def depth_point_cloud(self, camera: str = "front", per_object: bool = True):
        """Back-project a depth image into world-frame points, segmented by body.

        Returns dict object_id -> (N,3) (plus 'rack' and 'other') or None if no GL.
        """
        depth = self.render(camera, depth=True)
        if depth is None:
            return None
        seg = self.render(camera, segmentation=True)
        m = self.model
        cam = m.camera(camera)
        H, W = depth.shape
        fovy = np.radians(m.cam_fovy[cam.id])
        f = 0.5 * H / np.tan(fovy / 2)
        cx, cy = (W - 1) / 2, (H - 1) / 2
        v, u = np.mgrid[0:H, 0:W]
        z = depth
        x = (u - cx) * z / f
        y = -(v - cy) * z / f
        pts_cam = np.stack([x, y, -z], -1).reshape(-1, 3)   # MuJoCo camera looks along -z
        R = self.data.cam_xmat[cam.id].reshape(3, 3)
        t = self.data.cam_xpos[cam.id]
        pts = pts_cam @ R.T + t
        geom_id = seg[..., 0].reshape(-1)
        valid = (geom_id >= 0) & np.isfinite(z.reshape(-1)) & (z.reshape(-1) < 10)
        body_of_pt = np.full(len(pts), -1)
        body_of_pt[valid] = m.geom_bodyid[geom_id[valid]]
        out = {}
        for oid, bid in self._obj_body.items():
            out[oid] = pts[body_of_pt == bid].astype(np.float32)
        out["rack"] = pts[body_of_pt == self._rack_bid].astype(np.float32)
        return out

    # ------------------------------------------------------------------ misc
    def save_scene_xml(self, path=None):
        return save_scene_xml(self.cfg, path)
