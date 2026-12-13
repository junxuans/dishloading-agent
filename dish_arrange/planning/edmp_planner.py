"""Published EDMP prior, guided by the scene that is loaded right now.

The network is TemporalUNetModel255_N50 from https://github.com/vishal-2000/EDMP.
It was trained on diverse Franka trajectories, not on this dishwasher. At
planning time the collision cost is the intersection volume of the arm with
boxes taken from the current MuJoCo geoms, so a new layout is a new cost.
A path is accepted only when ``env.forbidden_contacts`` is clear, including a
carried mug. Nothing here is trained.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np

from ..contracts import ROBOT_ARM_BODIES, ROBOT_FINGER_BODIES, MotionResult
from .rrt import DIST_TOL, densify_path, shortcut_path

EDMP_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "EDMP"
WEIGHTS = EDMP_ROOT / "models" / "TemporalUNetModel255_N50"
STEPS = 255
HORIZON = 50
ROBOT_BODIES = set(ROBOT_ARM_BODIES) | set(ROBOT_FINGER_BODIES)


def scene_boxes(env, held_object: Optional[str] = None) -> np.ndarray:
    """One row per collision geom that is not the robot and not the carried object.

    Columns are center (3), quaternion xyzw (4), and full box size (3). Boxes and
    cylinders keep their orientation. Every other geom becomes a cube around its
    bounding sphere, so a mesh mug or a new obstacle still enters the cost.
    """
    import mujoco
    from scipy.spatial.transform import Rotation

    mujoco.mj_forward(env.model, env.data)
    rows = []
    for gid in range(env.model.ngeom):
        if env.model.geom_contype[gid] == 0 and env.model.geom_conaffinity[gid] == 0:
            continue
        body = int(env.model.geom_bodyid[gid])
        name = env.model.body(body).name
        if name in ROBOT_BODIES or name == held_object:
            continue
        center = np.array(env.data.geom_xpos[gid], dtype=np.float64)
        gtype = int(env.model.geom_type[gid])
        size = np.array(env.model.geom_size[gid], dtype=np.float64)
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            full = 2.0 * size[:3]
        elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            full = np.array([2.0 * size[0], 2.0 * size[0], 2.0 * size[1]])
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            full = np.full(3, 2.0 * size[0])
        else:
            radius = float(env.model.geom_rbound[gid])
            if radius < 1e-5:
                continue
            full = np.full(3, 2.0 * radius)
            rows.append(np.concatenate([center, quat, full]))
            continue
        rot = np.array(env.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        quat = Rotation.from_matrix(rot).as_quat()
        rows.append(np.concatenate([center, quat, np.maximum(full, 1e-4)]))
    if not rows:
        return np.zeros((0, 10))
    return np.stack(rows)


def guide_config(batch: int) -> dict:
    """Intersection-volume guidance. Clearance is small so thin obstacles still count."""
    schedule = 1.4 + np.arange(STEPS) / STEPS
    return {
        "batch_size_per_guide": batch,
        "total_batch_size": batch,
        "clearance": np.full((batch, STEPS), 0.02),
        "expansion": np.zeros((batch, STEPS)),
        "guidance_method": np.zeros((batch,)),
        "grad_norm": np.zeros((batch,)),
        "guidance_schedule": np.repeat(schedule[None, :], batch, axis=0),
        "volume_trust_region": np.full((batch,), 0.0008),
    }


def load_edmp():
    """Load the published weights once. Returns (denoiser, diffuser, guide class)."""
    cached = getattr(load_edmp, "bundle", None)
    if cached is not None:
        return cached
    if str(EDMP_ROOT) not in sys.path:
        sys.path.insert(0, str(EDMP_ROOT))
    import torch
    from diffusion.diffusion import Diffusion
    from diffusion.models.temporalunet import TemporalUNet

    def sample_posterior(self, xt, t, eps):
        """Same posterior step as EDMP. Newer NumPy rejects ``np.where`` on a scalar timestep."""
        batch, channels, horizon = xt.shape
        noise = np.random.multivariate_normal(np.zeros(horizon), np.eye(horizon), size=(batch, channels))
        if int(t) == 1:
            noise = np.zeros_like(noise)
        alpha = self.alpha[t - 1, np.newaxis, np.newaxis]
        alpha_bar = self.alpha_bar[t - 1, np.newaxis, np.newaxis]
        beta = self.beta[t - 1, np.newaxis, np.newaxis]
        previous = (xt - ((1 - alpha) / np.sqrt(1 - alpha_bar)) * eps) / np.sqrt(alpha) + beta * noise
        return previous.copy()

    Diffusion.p_sample_using_posterior = sample_posterior

    panda_data = types.ModuleType("pybullet_data")
    panda_data.getDataPath = lambda: str(EDMP_ROOT / "panda_data")
    sys.modules["pybullet_data"] = panda_data
    spec = importlib.util.spec_from_file_location("edmp_guide", EDMP_ROOT / "lib" / "guide.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original = torch.load

    def cpu_load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = cpu_load
    try:
        denoiser = TemporalUNet(
            model_name=str(WEIGHTS),
            input_dim=7,
            time_dim=32,
            dims=(32, 64, 128, 256, 512, 512),
            device="cpu",
        )
    finally:
        torch.load = original
    denoiser.eval()
    original_gradient = module.IntersectionVolumeGuide.get_gradient

    def finite_gradient(self, joint_input, start, goal, t):
        gradient = original_gradient(self, joint_input, start, goal, t)
        return np.nan_to_num(gradient)

    module.IntersectionVolumeGuide.get_gradient = finite_gradient
    bundle = (denoiser, Diffusion(T=STEPS, device="cpu"), module.IntersectionVolumeGuide)
    load_edmp.bundle = bundle
    return bundle


def carried_box(env, held_object, T_obj_tcp):
    """Box for the carried object, expressed in the gripper TCP frame.

    The object frame has its origin on the resting bottom, so the box center
    sits half the object's height above that origin.
    """
    extents = np.asarray(env.assets[held_object].extents, dtype=np.float64)
    center_in_obj = np.eye(4)
    center_in_obj[:3, 3] = np.array([0.0, 0.0, extents[2] / 2.0])
    tcp_to_center = np.linalg.inv(np.asarray(T_obj_tcp, dtype=np.float64)) @ center_in_obj
    return tcp_to_center, np.maximum(extents, 1e-3)


def attach_carried_box(guide, tcp_to_center, full_size):
    """Make the EDMP cost include a box that travels with the gripper."""
    import torch

    dims = torch.tensor(np.asarray(full_size, dtype=np.float32), device=guide.device).view(1, 3)
    extra = guide.get_link_vertices(dims)
    guide.link_vertices = torch.cat([guide.link_vertices, extra], dim=0)
    center = torch.tensor(tcp_to_center, dtype=torch.float32, device=guide.device)
    original = guide.get_link_transform

    def get_link_transform(joints):
        arm = original(joints)
        tcp = guide.get_end_effector_transform(joints)
        carried = (tcp @ center).unsqueeze(2)
        return torch.cat([arm, carried], dim=2)

    guide.get_link_transform = get_link_transform


def configuration_blocked(env, q, held_object, T_obj_tcp) -> bool:
    env.set_arm_q(q)
    if held_object is not None:
        env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
    return any(c["dist"] <= DIST_TOL for c in env.forbidden_contacts(held_object))


def plan_with_edmp(env, q_goal, q_start=None, *, held_object: Optional[str] = None,
                   T_obj_tcp: Optional[np.ndarray] = None, gripper: float = 0.0,
                   seed: int = 0, samples: int = 2) -> MotionResult:
    """Joint path from the EDMP prior, checked in this simulator. Restores ``env``."""
    if not (WEIGHTS / "weights_latest.pt").exists():
        return MotionResult(
            status="unreachable", phase="transport",
            reason=f"EDMP weights are not at {WEIGHTS}",
        )
    state = env.get_state()
    try:
        env.set_gripper(gripper)
        q_start = env.arm_q if q_start is None else np.asarray(q_start, dtype=np.float64)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        if configuration_blocked(env, q_start, held_object, T_obj_tcp):
            return MotionResult(status="collision", phase="transport",
                                reason="start configuration is in collision")
        if configuration_blocked(env, q_goal, held_object, T_obj_tcp):
            return MotionResult(status="collision", phase="transport",
                                reason="goal configuration is in collision")
        boxes = scene_boxes(env, held_object)
        if len(boxes) == 0:
            return MotionResult(status="unreachable", phase="transport",
                                reason="scene has no collision geometry for the EDMP cost")
        denoiser, diffuser, guide_cls = load_edmp()
        if held_object is not None:
            samples = max(samples, 8)
        guide = guide_cls(boxes, "cpu", guide_config(samples), samples)
        if held_object is not None:
            attach_carried_box(guide, *carried_box(env, held_object, T_obj_tcp))

        def segment_blocked(qa, qb):
            dense = densify_path([np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64)], 0.05)
            return any(configuration_blocked(env, q, held_object, T_obj_tcp) for q in dense)

        rng = np.random.default_rng(int(seed) + 1)
        batches = 2 if held_object is not None else 1
        free = []
        example = ""
        drawn = 0
        for batch in range(batches):
            np.random.seed(int(seed) + 1 + batch)
            paths = diffuser.denoise_guided(
                model=denoiser,
                guide=guide,
                batch_size=samples,
                traj_len=HORIZON,
                num_channels=7,
                condition=True,
                benchmarking=True,
                start=q_start,
                goal=q_goal,
                guidance_schedule=guide.guide_cfgs["guidance_schedule"],
            )
            print()
            drawn += samples
            for sample in np.asarray(paths):
                shortened = shortcut_path(sample.T, segment_blocked, rng, 40)
                traj = densify_path(shortened, 0.05)
                hit = None
                for q in traj:
                    if configuration_blocked(env, q, held_object, T_obj_tcp):
                        contacts = env.forbidden_contacts(held_object)
                        hit = next(c["kind"] for c in contacts if c["dist"] <= DIST_TOL)
                        break
                if hit is not None:
                    example = example or str(hit)
                    continue
                length = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
                free.append((length, traj))
            if free:
                break
        if not free:
            return MotionResult(
                status="unreachable", phase="transport",
                reason=f"edmp drew {drawn} trajectories, none collision-free in this scene ({example})",
                extra={"boxes": int(len(boxes))},
            )
        free.sort(key=lambda item: item[0])
        traj = free[0][1]
        return MotionResult(
            status="success",
            joint_traj=traj,
            gripper_cmds=np.full(len(traj), gripper),
            phase="transport",
            extra={"boxes": int(len(boxes)), "samples": samples},
        )
    finally:
        env.set_state(state)
