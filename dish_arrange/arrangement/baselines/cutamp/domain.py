"""GPU stage: the dish-rack problem expressed in cuTAMP. Imports torch / cuRobo / cuTAMP, no MuJoCo.

What is cuTAMP's and what is added (cuTAMP itself is imported unmodified from its checkout):

* cuTAMP unchanged: the PDDL-style domain (``tamp_domain``: MoveFree / Pick / MoveHolding / Place), the task-plan
  generator over skeletons (all execution orders), particle initialisation by sampling + cuRobo batched IK, the
  differentiable rollout of the skeleton, the constraint set (kinematic pose error, joint limits, self collision,
  robot / movable vs world collision through cuRobo, sphere-sphere overlap between robot and movables and between
  movables, stable placement = lowest sphere on the surface + spheres inside the surface region), the Adam
  particle optimiser, the heuristic over skeletons, satisfying-particle selection, and the cuRobo MotionGen
  pick/place motion solver (``motion_solver.solve_curobo``, re-implemented in ``plan.py`` with the changes below).
* Robot: cuRobo's Franka Panda (``franka.yml``, collision spheres ``franka_mesh.yml``) with the joint ranges of
  our MuJoCo FR3 written into a copy of the Panda URDF (Panda and FR3 share the kinematic chain; FR3 joint 6 goes
  to 4.62 rad, the Panda to 3.75; links/hand differ only in shape). TCP = MuJoCo ``tcp`` site: tool_from_ee =
  inverse(T_hand_tcp) (0.1034 m along the hand z), so cuTAMP's "tool" frame IS our ``Grasp`` TCP frame.
* Grasps: cuTAMP's 4-DOF top-down grasp sampler is replaced by our discrete hypotheses
  (``grasp_hypotheses(env, ids, n=4)``): a grasp particle is an index into the object's list.
* Placements: cuTAMP's placement is 4-DOF (x, y, z, yaw: the object stays upright). Ours is 6-DOF
  (x, y, z, a, tilt, b), T = Trans(x, y, z) Rz(a) Rx(tilt) Rz(b), so the tilt of the object axis from world up is
  exactly ``tilt``. Initialisation samples the tilt uniformly in the acceptance band, (a, b) uniformly for half
  the samples and within +-0.3 rad of the policy orientation of the kind (``policy.rack_pose``, the orientation
  orientation policy) for the other half, xy uniformly in a random cell, z from the rotated spheres (lowest
  sphere 1-10 mm above the surface, as cuTAMP's sampler does), and keeps the 1/4 least in collision (as cuTAMP).
  With a and b uniform only, 5-dish seed 0 had 10-35 % place-IK success per dish at initialisation and no
  satisfying particle in 120 s.
* Goal: HandEmpty and On(dish, rack_base) for every dish, with
  - ``rack_base_in_cell`` (replaces cuTAMP's ``<surface>_in_xy``): min over the 4 cells of the summed distance
    of the dish's spheres (xy) outside the cell box (``policy.cell_bounds``; extended FRONT_ALLOW past the open
    front so a mug handle may overhang it). The goal is "some cell"; cuTAMP's goal is a conjunction of ground
    atoms, so the disjunction over cells is this min.
  - ``rack_base_support`` (cuTAMP's): |lowest sphere bottom - (surface top + 2 mm)|.
  - ``Orientation/tilt_band`` (new): relu(lo - tilt) + relu(tilt - hi) in radians, (lo, hi) = ``policy.ACCEPT``
    (mugs >= 140 deg, bowls 95-135, plates 60-120; the "opening down" of mugs/bowls follows from tilt > 90).
  Physical stability (static equilibrium, leaning on a tine / the rim bar) is NOT expressible in cuTAMP's
  constraint set; only the geometric support proxy above is.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from curobo.geom.types import Cuboid
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.util_file import get_assets_path, get_robot_configs_path, join_path, load_yaml

import cutamp.robots.franka as cutamp_franka
import cutamp.tamp_world as cutamp_world
from cutamp.cost_function import CostFunction
from cutamp.costs import dist_from_bounds_jit
from cutamp.envs import TAMPEnvironment
from cutamp.particle_initialization import ParticleInitializer
from cutamp.robots import RobotContainer
from cutamp.robots.franka import get_franka_gripper_spheres, get_franka_kinematics_model
from cutamp.rollout import RolloutFunction, Rollout
from cutamp.tamp_domain import HandEmpty, MoveFree, MoveHolding, On, Pick, Place
from cutamp.task_planning.constraints import StablePlacement
from cutamp.utils.common import transform_spheres
from cutamp.utils.shapes import MultiSphere

SURFACE = "rack_base"
INFORMED_FRAC = 0.5         # fraction of placement samples drawn around the policy orientation (rest: uniform)
INFORMED_JITTER = 0.3       # rad, uniform jitter of a and b about the policy orientation
TABLE_DROP = 0.003          # table top lowered by this in the collision world (spheres touch the true table top)
ORIENT = "Orientation"
PANDA_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]


# --------------------------------------------------------------------------- robot
def fr3_urdf(limits: np.ndarray, out_dir: Path) -> Path:
    """Copy of cuRobo's Panda URDF with the FR3 joint ranges of our MuJoCo model (``limits`` (2, 7))."""
    src = Path(join_path(get_assets_path(), "robot/franka_description/franka_panda.urdf"))
    text = src.read_text()
    for j, name in enumerate(PANDA_JOINTS):
        pat = re.compile(r'(<joint name="%s" type="revolute">.*?<limit [^>]*?)lower="[^"]*" upper="[^"]*"' % name, re.S)
        text, n = pat.subn(r'\g<1>lower="%.4f" upper="%.4f"' % (limits[0, j], limits[1, j]), text, count=1)
        assert n == 1, name
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "fr3_limits_panda.urdf"
    dst.write_text(text)
    return dst


def install_fr3(limits: np.ndarray, q_home: np.ndarray, out_dir: Path) -> dict:
    """Make cuTAMP's Franka loaders (kinematics, IK, MotionGen) use the FR3 ranges. Returns the cuRobo cfg."""
    urdf = fr3_urdf(limits, out_dir)
    cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    kin = cfg["robot_cfg"]["kinematics"]
    kin["urdf_path"] = str(urdf)
    kin["asset_root_path"] = join_path(get_assets_path(), "robot/franka_description")
    kin["cspace"]["retract_config"] = [float(v) for v in q_home] + [0.04, 0.04]

    def fr3_cfg():
        import copy
        return copy.deepcopy(cfg)
    cutamp_franka.franka_curobo_cfg = fr3_cfg
    cutamp_world.franka_curobo_cfg = fr3_cfg
    return fr3_cfg()


def fr3_container(tensor_args: TensorDeviceType, T_hand_tcp: np.ndarray) -> RobotContainer:
    kin_model = get_franka_kinematics_model()
    joint_limits = kin_model.kinematics_config.joint_limits.position
    tool_from_ee = torch.as_tensor(np.linalg.inv(T_hand_tcp), dtype=torch.float32, device=tensor_args.device)
    return RobotContainer("panda", kin_model, joint_limits, get_franka_gripper_spheres(tensor_args), tool_from_ee)


def fk_check(container: RobotContainer, fk: dict) -> dict:
    """cuRobo Panda FK (panda_hand) vs MuJoCo FR3 FK (hand body) at the exported configurations."""
    q = torch.as_tensor(fk["q"], dtype=torch.float32, device=container.joint_limits.device)
    T = container.kin_model.get_state(q).ee_pose.get_matrix().cpu().double().numpy()
    Tm = fk["T_world_hand"]
    dp = np.linalg.norm(T[:, :3, 3] - Tm[:, :3, 3], axis=1)
    R = np.einsum("nji,njk->nik", T[:, :3, :3], Tm[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return dict(pos_err_max_mm=float(dp.max() * 1000), rot_err_max_deg=float(ang.max()), n=int(len(q)))


# --------------------------------------------------------------------------- pose parameterisations
def place_to_mat(p: torch.Tensor) -> torch.Tensor:
    """(..., 6) = (x, y, z, a, tilt, b) -> (..., 4, 4) = Trans(x, y, z) Rz(a) Rx(tilt) Rz(b) (differentiable)."""
    a, t, b = p[..., 3], p[..., 4], p[..., 5]
    ca, sa, ct, st, cb, sb = torch.cos(a), torch.sin(a), torch.cos(t), torch.sin(t), torch.cos(b), torch.sin(b)
    R = torch.stack([
        torch.stack([ca * cb - sa * ct * sb, -ca * sb - sa * ct * cb, sa * st], -1),
        torch.stack([sa * cb + ca * ct * sb, -sa * sb + ca * ct * cb, -ca * st], -1),
        torch.stack([st * sb, st * cb, ct], -1),
    ], -2)
    T = torch.zeros(*p.shape[:-1], 4, 4, dtype=p.dtype, device=p.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1.0
    return T


def tilt_of(T: torch.Tensor) -> torch.Tensor:
    """Angle (rad) of the object z axis from world up, smooth at 0 and pi."""
    z = T[..., :3, 2]
    return torch.atan2(torch.sqrt(z[..., 0] ** 2 + z[..., 1] ** 2 + 1e-12), z[..., 2])


def zxz_of(R: np.ndarray):
    """(a, tilt, b) with Rz(a) Rx(tilt) Rz(b) = R (tilt in [0, pi]; a = 0 when tilt is 0 or pi)."""
    t = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    if np.sin(t) < 1e-6:
        a, b = 0.0, float(np.arctan2(-R[0, 1], R[0, 0]))
    else:
        a, b = float(np.arctan2(R[0, 2], -R[1, 2])), float(np.arctan2(R[2, 0], R[2, 1]))
    chk = place_to_mat(torch.tensor([0.0, 0.0, 0.0, a, t, b], dtype=torch.float64))[:3, :3].numpy()
    assert np.abs(chk - R).max() < 1e-6, np.abs(chk - R).max()
    return a, t, b


def _list_pose(T: np.ndarray) -> list:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(w), float(x), float(y), float(z)]


# --------------------------------------------------------------------------- problem
class DishSpec:
    """Per-scene data the custom rollout / initialiser / cost need (from the exported pickle)."""

    def __init__(self, scene: dict, device: torch.device):
        self.scene = scene
        self.device = device
        self.object_ids: List[str] = list(scene["object_ids"])
        self.grasp_mats: Dict[str, torch.Tensor] = {}
        self.grasp_names: Dict[str, List[str]] = {}
        for oid in self.object_ids:
            gs = scene["objects"][oid]["grasps"]
            self.grasp_names[oid] = [g["name"] for g in gs]
            self.grasp_mats[oid] = torch.as_tensor(np.stack([g["T_obj_tcp"] for g in gs]), dtype=torch.float32,
                                                   device=device)
        self.bands = {oid: tuple(scene["objects"][oid]["band"]) for oid in self.object_ids}
        cells = np.asarray(scene["cells"], dtype=np.float64)       # (K, 4) xmin xmax ymin ymax, world
        cells[:, 0] -= scene["front_allow"]                        # open front (-x) of the yaw-0 rack
        self.cell_lo = torch.as_tensor(cells[:, [0, 2]], dtype=torch.float32, device=device)
        self.cell_hi = torch.as_tensor(cells[:, [1, 3]], dtype=torch.float32, device=device)
        self.base_top = float(scene["rack"]["base_top"])
        # policy orientation of each dish (``policy.rack_pose``: mugs inverted, bowls lean_y 120, plate lean 110)
        # as (a, tilt, b) of place_to_mat; used by the informed half of the placement sampler
        self.nominal = {oid: zxz_of(np.asarray(scene["objects"][oid]["T_nominal_cell1"])[:3, :3])
                        for oid in self.object_ids}

    def tilt_range(self, oid: str):
        _, lo, hi = self.bands[oid]
        return math.radians(lo), math.radians(hi)


def build_env(scene: dict, tensor_args: TensorDeviceType) -> TAMPEnvironment:
    statics = []
    t = scene["table"]
    pose = list(t["pose"]); pose[2] -= TABLE_DROP
    statics.append(Cuboid(name="table", dims=list(t["dims"]), pose=pose, color=[235, 196, 145]))
    for c in scene["rack_wires"]:
        statics.append(Cuboid(name=c["name"], dims=list(c["dims"]), pose=list(c["pose"]), color=[140, 145, 150]))
    b = scene["rack_base"]
    base = Cuboid(name=SURFACE, dims=list(b["dims"]), pose=list(b["pose"]), color=[120, 125, 130])
    statics.append(base)
    movables = []
    for oid in scene["object_ids"]:
        o = scene["objects"][oid]
        sph = torch.as_tensor(o["spheres"], dtype=torch.float32)
        movables.append(MultiSphere(name=oid, spheres=sph, pose=_list_pose(o["T_world_obj"]),
                                    color=[220, 220, 230], tensor_args=tensor_args))
    goal = frozenset({HandEmpty.ground(), *[On.ground(m.name, SURFACE) for m in movables]})
    return TAMPEnvironment(name=f"dish_{scene['setting']}_seed{scene['seed']}", movables=movables, statics=statics,
                           type_to_objects={"Movable": movables, "Surface": [base]}, goal_state=goal)


def grasp_mat(spec: DishSpec, oid: str, g: torch.Tensor) -> torch.Tensor:
    """Grasp particles (P, 1) (index into the object's hypotheses) -> obj_from_tool (P, 4, 4)."""
    return spec.grasp_mats[oid][g[..., 0].long()]


class DishRollout(RolloutFunction):
    """``RolloutFunction`` with discrete grasps and 6-DOF placements (Pick / Place / Move* only)."""

    def __init__(self, plan_skeleton, world, config, spec: DishSpec):
        super().__init__(plan_skeleton, world, config)
        self.spec = spec

    def __call__(self, particles) -> Rollout:
        num_particles = particles["q0"].shape[0]
        confs = torch.stack([particles[conf] for conf in self.conf_params], dim=1)
        robot_state = self.world.kin_model.get_state(confs.view(-1, confs.shape[-1]))
        world_from_ee = robot_state.ee_pose.get_matrix().view(num_particles, confs.shape[1], 4, 4)
        robot_spheres = robot_state.get_link_spheres().view(num_particles, confs.shape[1], -1, 4)
        world_from_tool_desired, gripper_close, action_params = [], [], []
        action_to_ts, action_to_pose_ts, ts_to_pose_ts = {}, {}, {}
        obj_to_pose = {o.name: [self.obj_to_initial_pose[o.name].expand(num_particles, -1, -1)]
                       for o in self.world.movables}
        grasp_of = {}
        ts, pose_ts = 0, 0
        for ground_op in self.plan_skeleton:
            name = ground_op.operator.name
            if name in (MoveFree.name, MoveHolding.name):
                continue
            if name == Pick.name:
                obj, g, _ = ground_op.values
                grasp_of[g] = grasp_mat(self.spec, obj, particles[g])
                world_from_tool_desired.append(obj_to_pose[obj][-1] @ grasp_of[g])
                gripper_close.append(True)
                action_params.append(g)
                action_to_ts[g] = ts
                action_to_pose_ts[g] = pose_ts
            elif name == Place.name:
                obj, g, pl, _, _ = ground_op.values
                world_from_obj = place_to_mat(particles[pl])
                for o in self.world.movables:
                    obj_to_pose[o.name].append(world_from_obj if o.name == obj else obj_to_pose[o.name][-1])
                pose_ts += 1
                world_from_tool_desired.append(world_from_obj @ grasp_of[g])
                gripper_close.append(False)
                action_params.append(pl)
                action_to_ts[pl] = ts
                action_to_pose_ts[pl] = pose_ts
            else:
                raise ValueError(f"Unsupported operator {name}")
            ts_to_pose_ts[ts] = pose_ts
            ts += 1
        world_from_tool_desired = torch.stack(world_from_tool_desired, dim=1)
        return Rollout(
            num_particles=num_particles, confs=confs, conf_params=self.conf_params, robot_spheres=robot_spheres,
            world_from_ee=world_from_ee, world_from_tool_desired=world_from_tool_desired,
            world_from_ee_desired=world_from_tool_desired @ self.world.tool_from_ee, gripper_close=gripper_close,
            action_params=action_params, obj_to_pose={k: torch.stack(v, dim=1) for k, v in obj_to_pose.items()},
            action_to_ts=action_to_ts, action_to_pose_ts=action_to_pose_ts, ts_to_pose_ts=ts_to_pose_ts)


class DishInitializer(ParticleInitializer):
    """cuTAMP's initialiser with our grasp hypotheses and band-sampled 6-DOF placements (subgraph cache kept)."""

    def __init__(self, world, config, spec: DishSpec, seed: int = 0):
        super().__init__(world, config)
        self.spec = spec
        self.gen = torch.Generator(device=world.device)
        self.gen.manual_seed(seed)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.world.device, generator=self.gen)

    def __call__(self, plan_skeleton, verbose: bool = True):
        cfg, world, P = self.config, self.world, self.config.num_particles
        particles = {"q0": self.q_init.clone()}
        deferred = set()
        for ground_op in plan_skeleton:
            name, params = ground_op.operator.name, ground_op.values
            if name == MoveFree.name:
                deferred.add(params[2])
            elif name == MoveHolding.name:
                deferred.add(params[4])
            elif name == Pick.name:
                obj, g, q = params
                if obj in self.pick_cache:
                    particles[g] = self.pick_cache[obj]["g"].clone()
                    particles[q] = self.pick_cache[obj]["q"].clone()
                    deferred.discard(q)
                    continue
                G = len(self.spec.grasp_names[obj])
                idx = torch.floor(self._rand(P) * G).clamp(max=G - 1)
                particles[g] = idx[:, None]
                world_from_ee = world.get_object_pose(obj) @ grasp_mat(self.spec, obj, particles[g]) @ world.tool_from_ee
                ik = world.ik_solver.solve_batch(Pose.from_matrix(world_from_ee), seed_config=None)
                particles[q] = ik.solution[:, 0]
                deferred.discard(q)
                if cfg.cache_subgraphs:
                    self.pick_cache[obj] = {"g": particles[g], "q": particles[q], "ik_success": ik.success}
            elif name == Place.name:
                obj, g, pl, surface, q = params
                key = (obj, surface)
                if key in self.place_cache and (self.place_cache[key]["g"] == particles[g]).all():
                    particles[pl] = self.place_cache[key]["pl"].clone()
                    particles[q] = self.place_cache[key]["q"].clone()
                    deferred.discard(q)
                    continue
                particles[pl] = self.sample_placements(obj, 4 * P, P)
                world_from_ee = place_to_mat(particles[pl]) @ grasp_mat(self.spec, obj, particles[g]) @ world.tool_from_ee
                ik = world.ik_solver.solve_batch(Pose.from_matrix(world_from_ee), seed_config=None)
                particles[q] = ik.solution[:, 0]
                deferred.discard(q)
                if cfg.cache_subgraphs:
                    self.place_cache[key] = {"pl": particles[pl], "q": particles[q], "g": particles[g],
                                             "ik_success": ik.success}
            else:
                raise NotImplementedError(name)
        if deferred:
            raise RuntimeError(f"Deferred parameters not resolved: {deferred}")
        return particles

    def sample_placements(self, obj: str, n: int, keep: int) -> torch.Tensor:
        """n band-sampled 6-DOF placements over the cells, the ``keep`` least in collision with the world."""
        spec, world = self.spec, self.world
        lo, hi = spec.tilt_range(obj)
        K = spec.cell_lo.shape[0]
        cell = torch.floor(self._rand(n) * K).long().clamp(max=K - 1)
        xy = spec.cell_lo[cell] + self._rand(n, 2) * (spec.cell_hi[cell] - spec.cell_lo[cell])
        a = (self._rand(n) * 2 - 1) * math.pi
        b = (self._rand(n) * 2 - 1) * math.pi
        t = lo + self._rand(n) * (hi - lo)
        # informed half: the policy orientation of the kind, +-INFORMED_JITTER rad about
        # it in a and b, the tilt still uniform in the band
        a0, _, b0 = spec.nominal[obj]
        inf = self._rand(n) < INFORMED_FRAC
        a = torch.where(inf, a0 + (self._rand(n) * 2 - 1) * INFORMED_JITTER, a)
        b = torch.where(inf, b0 + (self._rand(n) * 2 - 1) * INFORMED_JITTER, b)
        p = torch.stack([xy[:, 0], xy[:, 1], torch.zeros_like(a), a, t, b], -1)
        sph = world.get_collision_spheres(obj)
        R = place_to_mat(p)[:, :3, :3]
        zmin = (torch.einsum("nij,mj->nmi", R, sph[:, :3])[..., 2] - sph[None, :, 3]).min(-1).values
        p[:, 2] = spec.base_top - zmin + 1e-3 + self._rand(n) * 9e-3
        spheres = transform_spheres(sph, place_to_mat(p))
        coll = world.collision_fn(spheres[:, None].contiguous())[:, 0]
        best = coll.topk(keep, largest=False).indices
        return p[best].contiguous()


FINGER_LINKS = ("panda_leftfinger", "panda_rightfinger")


def finger_sphere_mask(world) -> torch.Tensor:
    """(R,) bool: which of cuRobo's robot link spheres belong to the fingers."""
    kc = world.kin_model.kinematics_config
    ids = [kc.link_name_to_idx_map[n] for n in FINGER_LINKS if n in kc.link_name_to_idx_map]
    m = torch.zeros_like(kc.link_sphere_idx_map, dtype=torch.bool)
    for i in ids:
        m |= kc.link_sphere_idx_map == i
    return m


class DishCost(CostFunction):
    """cuTAMP's cost function; stable placement over "some cell" and the orientation band added, and the
    finger spheres exempt from overlap with the dish they hold at its own pick / place timestep.

    That exemption is our env's convention (``contracts.ROBOT_FINGER_BODIES``: finger/object contact is expected
    during grasps; the grasp hypotheses are collision free in MuJoCo). With cuRobo's finger spheres (+4 mm buffer)
    and the dish's 8 mm spheres, the plate's rim pinches overlapped the plate itself in cuTAMP's model, so the
    optimiser pushed the plate's pick configuration off its IK solution (5-dish seed 0: 6 % of the particles kept
    the plate's pick kinematics, no satisfying particle at 1024 or 2048 particles)."""

    def __init__(self, plan_skeleton, world, config, spec: DishSpec):
        super().__init__(plan_skeleton, world, config)
        self.spec = spec
        self.not_finger = ~finger_sphere_mask(world)
        self.own_ts = {}                         # object -> [timestep of its Pick, of its Place]
        ts = 0
        for gop in plan_skeleton:
            if gop.operator.name in (Pick.name, Place.name):
                self.own_ts.setdefault(gop.values[0], []).append(ts)
                ts += 1

    def collision_costs(self, rollout, obj_to_spheres):
        from cutamp.costs import sphere_to_sphere_overlap
        out = super().collision_costs(rollout, obj_to_spheres)
        robot = rollout["robot_spheres"]                                   # (P, T, R, 4)
        pose_ts = list(rollout["ts_to_pose_ts"].values())
        total = torch.zeros(robot.shape[:2], dtype=robot.dtype, device=robot.device)
        for obj, sph in obj_to_spheres.items():
            s_t = sph[:, pose_ts]                                         # (P, T, N, 4)
            ov = sphere_to_sphere_overlap(robot, s_t, activation_distance=self.config.gripper_activation_distance)
            own = self.own_ts.get(obj, [])
            if own:
                ov_nf = sphere_to_sphere_overlap(robot[:, own][:, :, self.not_finger], s_t[:, own],
                                                 activation_distance=self.config.gripper_activation_distance)
                ov = ov.clone()
                ov[:, own] = ov_nf
            total = total + ov
        out["values"]["robot_to_movables"] = total
        return out

    def _placed(self, rollout, obj_to_spheres):
        for con in self.stable_placement_constraints:
            obj, _, placement, surface = con.params
            pose_ts = rollout["action_to_pose_ts"][placement]
            yield obj, surface, pose_ts, obj_to_spheres[obj][:, pose_ts], rollout["obj_to_pose"][obj][:, pose_ts]

    def stable_placement_costs(self, rollout, obj_to_spheres):
        if not self.stable_placement_constraints:
            return None
        in_cell, support = [], []
        for obj, surface, _, sph, _ in self._placed(rollout, obj_to_spheres):
            xy = sph[..., :2]                                                   # (P, N, 2)
            d = torch.stack([dist_from_bounds_jit(xy, self.spec.cell_lo[k], self.spec.cell_hi[k]).sum(-1)
                             for k in range(self.spec.cell_lo.shape[0])], -1)   # (P, K)
            in_cell.append(d.min(-1).values)
            bottom = (sph[..., 2] - sph[..., 3]).min(-1).values
            support.append(torch.abs(bottom - self.surface_to_target_z[surface]))
        return {"type": "constraint", "constraints": self.stable_placement_constraints,
                "values": {f"{SURFACE}_in_cell": torch.stack(in_cell, 1), f"{SURFACE}_support": torch.stack(support, 1)}}

    def orientation_costs(self, rollout, obj_to_spheres):
        viol = []
        for obj, _, _, _, T in self._placed(rollout, obj_to_spheres):
            lo, hi = self.spec.tilt_range(obj)
            t = tilt_of(T)
            viol.append(torch.relu(lo - t) + torch.relu(t - hi))
        return {"type": "constraint", "constraints": [], "values": {"tilt_band": torch.stack(viol, 1)}}

    def __call__(self, rollout):
        cost_dict = super().__call__(rollout)
        obj_to_spheres = {o.name: transform_spheres(self.world.get_collision_spheres(o), rollout["obj_to_pose"][o.name])
                          for o in self.world.movables}
        cost_dict[ORIENT] = self.orientation_costs(rollout, obj_to_spheres)
        return cost_dict


def constraint_tolerances() -> dict:
    from cutamp.scripts.utils import default_constraint_to_tol
    tol = {k: dict(v) for k, v in default_constraint_to_tol.items()}
    tol[StablePlacement.type].update({f"{SURFACE}_in_cell": 1e-3, f"{SURFACE}_support": 1e-2})
    tol[ORIENT] = {"tilt_band": 1e-3}
    return tol


def cost_multipliers() -> dict:
    from cutamp.scripts.utils import default_constraint_to_mult
    mult = {k: dict(v) for k, v in default_constraint_to_mult.items()}
    mult[StablePlacement.type].update({f"{SURFACE}_support": 2.0})      # as cuTAMP's goal_support
    mult[ORIENT] = {"tilt_band": 1.0}
    return mult
