"""GPU stage: run cuTAMP on an exported scene and motion-plan the best particles with cuRobo.

``run_scene`` follows ``cutamp.algorithm.run_cutamp`` step by step (task-plan generator -> initial skeletons with
particles -> heuristic sort -> Adam particle optimisation per skeleton until a satisfying particle -> cuRobo
MotionGen), with the dish-rack rollout / initialiser / cost of ``domain.py``. Differences, all logged in the result:

* after optimisation, up to ``motion_tries`` satisfying particles (lowest soft cost first) are tried with the
  motion solver instead of only the best one, and on failure the loop continues with the next skeleton while
  the optimisation budget lasts (cuTAMP raises on a motion failure);
* pre-grasp / lift / pre-place / post-release offsets: cuTAMP uses 5 cm back along the gripper axis, which for
  its own top-down grasps is 5 cm straight up. Our grasps are not top-down (horizontal handle pinches, tilted
  rim pinches): backing a held mug 5 cm horizontally inside a rack cell hits the tines (first 2-mug test: every
  pre-place pose IK_FAIL), and with a 5 cm lift the mug swinging on its handle pinch knocked the other staged
  mug into the rack (second test). Each offset is therefore tried with our planner's distances first
  (``pick_place.APPROACH_Z`` 10 cm pre-grasp, ``LIFT_Z`` 15 cm lift, ``HOVER_Z`` 12 cm pre-place, 10 cm retract),
  straight up then along the gripper axis (retract: axis first), then with cuTAMP's 5 cm;
* two MotionGens (``solve_motion``): free-space moves with 1.5 cm clearance (our RRT planner's margin), the
  5 cm contact moves with cuTAMP's 0 cm;
* a motion failure keeps the objects whose pick and place both succeeded (a partial plan, executed like a
  partial ``plan_task`` plan).
"""
from __future__ import annotations

import logging
import pickle
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from curobo.geom.sphere_fit import SphereFitType
from curobo.geom.types import Sphere
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

from cutamp.algorithm import heuristic_fn
from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.constraint_checker import ConstraintChecker
from cutamp.cost_reduction import CostReducer
from cutamp.envs import TAMPEnvironment
from cutamp.optimize_plan import ParticleOptimizer
from cutamp.tamp_domain import MoveFree, MoveHolding, Pick, Place, all_tamp_operators
from cutamp.tamp_world import TAMPWorld, check_tamp_world_not_in_collision
from cutamp.task_planning import task_plan_generator
from cutamp.utils.common import get_world_cfg
from cutamp.utils.timer import TorchTimer
from cutamp.utils.visualizer import MockVisualizer

from . import domain as D

_log = logging.getLogger("cutamp_dish")


def patch_curobo_kernels(min_d_opt: int = 64) -> None:
    """Use cuRobo's PyTorch L-BFGS step / line search / best-update for trajectory optimisation.

    On our H100 nodes (driver 610.57, CUDA 12.4 build, torch 2.5.1) cuRobo v0.7.8's fused ``lbfgs_step_cu`` and
    ``line_search_cu`` kernels raise "CUDA error: an illegal instruction" for the trajopt problem size
    (d_opt = 32 x 7); cuRobo's own ``tests/trajopt_test.py`` fails the same way while the IK tests pass. cuRobo has
    a PyTorch fallback for each kernel (``use_cuda_kernel`` / ``use_cuda_line_search_kernel`` /
    ``use_cuda_update_best_kernel`` = False); it is switched on for optimisers with d_opt > ``min_d_opt`` only, so
    the IK solver (d_opt = 7, used by cuTAMP's particle initialisation) keeps the fused kernels.
    """
    import curobo.opt.newton.lbfgs as lbfgs
    if getattr(lbfgs.LBFGSOpt, "_dish_patched", False):
        return
    orig = lbfgs.LBFGSOpt.__init__

    def init(self, config=None):
        orig(self, config)
        if self.d_opt > min_d_opt:
            self.use_cuda_kernel = False
            self.use_cuda_line_search_kernel = False
            self.use_cuda_update_best_kernel = False
    lbfgs.LBFGSOpt.__init__ = init
    lbfgs.LBFGSOpt._dish_patched = True


patch_curobo_kernels()


def _sample_skeleton(plan_gen, world, config, timer, idx, checker, reducer, init, spec):
    skel = next(plan_gen)
    with timer.time("initialize_particles"):
        particles = init(skel, verbose=False)
    rollout_fn = D.DishRollout(skel, world, config, spec)
    cost_fn = D.DishCost(skel, world, config, spec)
    with torch.no_grad():
        cost_dict = cost_fn(rollout_fn(particles))
        heur = heuristic_fn(skel, cost_dict, checker, verbose=False)
        mask = checker.get_mask(cost_dict, verbose=False)
    return dict(idx=idx, plan_skeleton=skel, particles=particles, rollout_fn=rollout_fn, cost_fn=cost_fn,
                heuristic=heur, num_satisfying=int(mask.sum().item())), int(mask.sum().item())


def satisfying_particles(plan_info, checker, reducer, k: int) -> List[dict]:
    """Up to ``k`` satisfying particles, lowest soft cost (trajectory length) first."""
    with torch.no_grad():
        cost_dict = plan_info["cost_fn"](plan_info["rollout_fn"](plan_info["particles"]))
        mask = checker.get_mask(cost_dict, verbose=False)
        soft = reducer.soft_costs(cost_dict)
    idx = torch.nonzero(mask).flatten()
    idx = idx[torch.argsort(soft[idx])][:k]
    return [{name: v[i].detach().clone() for name, v in plan_info["particles"].items()} for i in idx.tolist()]


def constraint_report(plan_info, checker) -> Dict[str, int]:
    """Number of particles satisfying each constraint (diagnostic of what cuTAMP could not meet)."""
    with torch.no_grad():
        cost_dict = plan_info["cost_fn"](plan_info["rollout_fn"](plan_info["particles"]))
        full = checker.get_full_mask(cost_dict)
    out = {}
    for ct, d in full.items():
        for name, m in d.items():
            out[f"{ct}/{name}"] = int((m.all(1) if m.ndim == 2 else m).sum().item())
            if m.ndim == 2:                                   # per timestep / per placed object
                out[f"{ct}/{name}/cols"] = m.sum(0).tolist()
    return out


# --------------------------------------------------------------------------- motion
def make_motion_gen(env: TAMPEnvironment, world: TAMPWorld, robot_cfg: dict, activation: float) -> MotionGen:
    """cuTAMP's ``TAMPWorld.get_motion_gen`` without its side effects on the TAMP world: ``get_world_cfg`` extends
    ``env.movables`` in place with the statics, and ``update_obstacle_pose(..., update_cpu_reference=True)`` writes
    the placed pose into the obstacle object itself, i.e. into ``world.get_object_pose`` (a second motion attempt
    then picked the mug where the first attempt had placed it). The MotionGen gets deep copies."""
    import copy
    max_sph = max(len(world.get_collision_spheres(o)) for o in env.movables)
    robot_cfg["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = max_sph
    copy_env = TAMPEnvironment(env.name, copy.deepcopy(list(env.movables)), copy.deepcopy(list(env.statics)),
                               env.type_to_objects, env.goal_state)
    world_cfg = get_world_cfg(copy_env, include_movables=True)
    cfg = MotionGenConfig.load_from_robot_config(robot_cfg=robot_cfg, world_model=world_cfg, use_cuda_graph=True,
                                                 collision_activation_distance=activation)
    return MotionGen(cfg)


def _spheres_fn(world, obj):
    def get_bounding_spheres(self, *args, **kwargs) -> List[Sphere]:
        spheres = world.get_collision_spheres(obj)
        obj_pose = Pose.from_list(self.pose, self.tensor_args)
        pre = kwargs.get("pre_transform_pose")
        if pre is not None:
            obj_pose = pre.multiply(obj_pose)
        pts = obj_pose.transform_points(self.tensor_args.to_device(spheres[:, :3].cpu().numpy())).cpu().view(-1, 3).numpy()
        rad = spheres[:, 3].cpu().numpy()
        return [Sphere(name=f"{self.name}_sph_{i}", pose=[*pts[i].tolist(), 1, 0, 0, 0], radius=float(rad[i]))
                for i in range(len(pts))]
    return get_bounding_spheres


FREE_PHASES = ("approach", "transport", "home")   # free-space moves: planned with the clearance MotionGen


def solve_motion(motion_gens, skel, particle: dict, world: TAMPWorld, spec, init_pose: Dict[str, torch.Tensor],
                 timeout: float = 0.5) -> dict:
    """``cutamp.motion_solver.solve_curobo`` for our grasp / placement parameterisation.

    ``motion_gens`` = (free, fine): ``free`` has ``FREE_MARGIN`` collision activation distance (our RRT planner's
    free-space clearance, ``pick_place.PLAN_MARGIN``) and plans the free-space moves (to the pre-grasp pose, the
    transport to the pre-place pose, home), falling back to ``fine`` if its start state is within the margin;
    ``fine`` has cuTAMP's 0 cm and plans the short moves that end in contact (grasp, lift, place, retract). Both
    world models are kept in sync (obstacle poses, attach / detach). The dish being grasped is disabled as an
    obstacle for the final grasp move (its fingers close on it; it is attached right after), and the dish just
    released is not an obstacle for the back-off move (the open fingers still touch it: INVALID_START_STATE). cuTAMP itself uses one MotionGen at 0 cm:
    in the first 2-mug execution its transfer arm brushed the staged mug 0.9 cm out of its pose and the next
    handle pinch then closed 1 cm off the handle and dropped the mug.

    Returns dict(segments=[(kind, payload)], placed=[obj...], ok, failure). Segments: ("traj", obj, phase,
    positions (T, 7), dt) and ("grip", obj, "close" | "open"). The world models are reset to the initial poses.
    """
    mg_free, mg_fine = motion_gens
    dev = world.device
    plan_cfg = MotionGenPlanConfig(timeout=timeout, enable_finetune_trajopt=False)
    obj_pose = {k: v.clone() for k, v in init_pose.items()}

    def set_pose(name, T):
        for mg in motion_gens:
            mg.world_collision.update_obstacle_pose(name, Pose.from_matrix(T), update_cpu_reference=True)
            mg.world_coll_checker.enable_obstacle(enable=True, name=name)

    for name in obj_pose:
        set_pose(name, obj_pose[name])
    def up(d):                       # d straight up in the world
        M = torch.eye(4, device=dev); M[2, 3] = d
        return lambda T: M @ T

    def back(d):                     # d back along the gripper axis (cuTAMP's offset, 5 cm there)
        M = torch.eye(4, device=dev); M[2, 3] = -d
        return lambda T: T @ M
    # our planner's distances first (pick_place.APPROACH_Z / LIFT_Z / HOVER_Z), then cuTAMP's 5 cm
    pre_grasp = (up(0.10), back(0.10), up(0.05), back(0.05))
    lifts = (up(0.15), up(0.05))
    pre_place = (up(0.12), back(0.12), up(0.05), back(0.05))
    retracts = (back(0.10), up(0.10), back(0.05), up(0.05))
    last = JointState.from_position(particle["q0"][None].clone())
    segs, placed, pending = [], [], []
    grasp_mats = {}
    t0 = time.perf_counter()

    def ok(r):
        return bool(r.success.item() if torch.is_tensor(r.success) else r.success)

    def plan(start, T_goal, obj, phase):
        r = None
        for mg in ((mg_free, mg_fine) if phase in FREE_PHASES else (mg_fine,)):
            r = mg.plan_single(start, Pose.from_matrix(T_goal), plan_cfg)
            if ok(r):
                break
        if not ok(r):
            raise RuntimeError(f"{obj} {phase}: {r.status}")
        p = r.get_interpolated_plan()
        pending.append(("traj", obj, phase, p.position.detach().cpu().numpy().astype(np.float64), float(r.interpolation_dt)))
        return JointState.from_position(p.position[-1:].clone())

    def plan_offset(start, T_goal, offsets, obj, phase):
        err = None
        for off in offsets:
            try:
                return plan(start, off(T_goal), obj, phase)
            except RuntimeError as e:
                err = e
        raise err

    def ee_of(js):
        return world.kin_model.get_state(js.position).ee_pose.get_matrix()[0]

    def detach_all():
        for mg in motion_gens:
            try:
                mg.detach_object_from_robot("attached_object")
            except Exception:
                pass

    try:
        for gop in skel:
            name = gop.operator.name
            if name in (MoveFree.name, MoveHolding.name):
                continue
            if name == Pick.name:
                obj, g, _ = gop.values
                grasp_mats[g] = D.grasp_mat(spec, obj, particle[g][None])[0]
                T_ee = obj_pose[obj] @ grasp_mats[g] @ world.tool_from_ee
                last = plan_offset(last, T_ee, pre_grasp, obj, "approach")
                for mg in motion_gens:           # the fingers close on it: no collision with the dish being grasped
                    mg.world_coll_checker.enable_obstacle(enable=False, name=obj)
                try:
                    last = plan(last, T_ee, obj, "grasp")
                except RuntimeError:
                    for mg in motion_gens:
                        mg.world_coll_checker.enable_obstacle(enable=True, name=obj)
                    raise
                pending.append(("grip", obj, "close"))
                for mg in motion_gens:
                    obstacle = mg.world_model.get_obstacle(obj)
                    old = obstacle.get_bounding_spheres
                    obstacle.get_bounding_spheres = _spheres_fn(world, obj).__get__(obstacle)
                    mg.attach_objects_to_robot(last, object_names=[obj], surface_sphere_radius=0.005,
                                               sphere_fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
                                               voxelize_method="subdivide")
                    obstacle.get_bounding_spheres = old
            elif name == Place.name:
                obj, g, pl, _, _ = gop.values
                T_ee0 = ee_of(last)
                obj_from_ee = torch.inverse(obj_pose[obj]) @ T_ee0
                last = plan_offset(last, T_ee0, lifts, obj, "lift")
                T_obj = D.place_to_mat(particle[pl][None])[0]
                T_ee = T_obj @ grasp_mats[g] @ world.tool_from_ee
                last = plan_offset(last, T_ee, pre_place, obj, "transport")
                last = plan(last, T_ee, obj, "place")
                pending.append(("grip", obj, "open"))
                detach_all()
                obj_pose[obj] = ee_of(last) @ torch.inverse(obj_from_ee)
                set_pose(obj, obj_pose[obj])
                segs.extend(pending); pending.clear()
                placed.append(obj)
                for mg in motion_gens:           # the open fingers still touch it: not an obstacle for the back-off
                    mg.world_coll_checker.enable_obstacle(enable=False, name=obj)
                try:
                    last = plan_offset(last, ee_of(last), retracts, obj, "retract")   # back off the release
                finally:
                    for mg in motion_gens:
                        mg.world_coll_checker.enable_obstacle(enable=True, name=obj)
                segs.extend(pending); pending.clear()
        for mg in motion_gens:
            r = mg.plan_single_js(last, JointState.from_position(particle["q0"][None].clone()), plan_cfg)
            if ok(r):
                p = r.get_interpolated_plan()
                pending.append(("traj", "", "home", p.position.detach().cpu().numpy().astype(np.float64),
                                float(r.interpolation_dt)))
                break
        segs.extend(pending); pending.clear()
        return dict(segments=segs, placed=placed, ok=True, failure="", motion_s=time.perf_counter() - t0)
    except RuntimeError as e:
        detach_all()
        return dict(segments=segs, placed=placed, ok=False, failure=str(e), motion_s=time.perf_counter() - t0)


def decode(skel, particle: dict, spec) -> List[dict]:
    """Ordered (object, grasp index/name, target T_world_obj, pick / place confs) of a particle."""
    out, grasp_of = [], {}
    for gop in skel:
        name = gop.operator.name
        if name == Pick.name:
            obj, g, q = gop.values
            grasp_of[obj] = (g, int(particle[g][0].item()), q)
        elif name == Place.name:
            obj, g, pl, _, q = gop.values
            gi = grasp_of[obj][1]
            T = D.place_to_mat(particle[pl][None])[0].detach().cpu().double().numpy()
            out.append(dict(object=obj, grasp_idx=gi, grasp=spec.grasp_names[obj][gi], T_world_obj=T,
                            place_param=particle[pl].detach().cpu().numpy().tolist(),
                            tilt_deg=float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))),
                            q_pick=particle[grasp_of[obj][2]].detach().cpu().numpy(),
                            q_place=particle[q].detach().cpu().numpy()))
    return out


# --------------------------------------------------------------------------- driver
FREE_MARGIN = 0.015          # = planning.pick_place.PLAN_MARGIN


def run_scene(scene: dict, config: TAMPConfiguration, robot_dir, motion_tries: int = 5, seed: int = 0,
              free_margin: float = FREE_MARGIN) -> dict:
    """cuTAMP on one exported scene. Returns a plain-python result (plans, timings, diagnostics)."""
    validate_tamp_config(config)
    torch.manual_seed(seed)
    tensor_args = TensorDeviceType()
    t_setup = time.perf_counter()
    robot_cfg = D.install_fr3(scene["arm_limits"], scene["q_init"], robot_dir)
    container = D.fr3_container(tensor_args, scene["T_hand_tcp"])
    fk = D.fk_check(container, scene["fk"])
    env = D.build_env(scene, tensor_args)
    spec = D.DishSpec(scene, tensor_args.device)
    q_init = tensor_args.to_device(np.asarray(scene["q_init"], dtype=np.float32))
    timer = TorchTimer()
    world = TAMPWorld(env, tensor_args, robot=container, q_init=q_init,
                      collision_activation_distance=config.world_activation_distance)
    check_tamp_world_not_in_collision(world)
    if config.warmup_ik:
        world.warmup_ik_solver(config.num_particles)
    t_setup = time.perf_counter() - t_setup
    init_pose = {o.name: world.get_object_pose(o).clone() for o in world.movables}
    checker = ConstraintChecker(D.constraint_tolerances())
    reducer = CostReducer(D.cost_multipliers())
    init = D.DishInitializer(world, config, spec, seed=seed)
    optimizer = ParticleOptimizer(config, reducer, checker)
    visualizer = MockVisualizer()

    # ---- cuTAMP proper (timed): skeletons, particles, optimisation
    torch.cuda.synchronize()
    T0 = time.perf_counter()
    plan_gen = task_plan_generator(world.initial_state, world.goal_state, operators=all_tamp_operators,
                                   explored_state_check=config.explored_state_check)
    queue, t_first, n_init = [], None, 0
    for i in range(config.num_initial_plans):
        try:
            info, n_sat = _sample_skeleton(plan_gen, world, config, timer, i, checker, reducer, init, spec)
        except StopIteration:
            break
        n_init += 1
        queue.append(info)
        if n_sat > 0:
            t_first = time.perf_counter() - T0
            break
    queue.sort(key=lambda x: x["heuristic"])
    ik_init = {f"pick/{k}": int(v["ik_success"].sum().item()) for k, v in init.pick_cache.items()}
    ik_init.update({f"place/{k[0]}": int(v["ik_success"].sum().item()) for k, v in init.place_cache.items()})
    _log.info(f"IK success at initialisation (of {config.num_particles}): {ik_init}")
    t_init = time.perf_counter() - T0
    _log.info(f"{n_init} skeletons sampled in {t_init:.1f}s; heuristics "
              + ", ".join(f"{q['heuristic']:.1f}" for q in queue[:5]))
    timer.start("first_solution")
    timer.start("start_optimization")
    attempts, result, opt_rows = [], None, []
    motion_gen, t_mg_setup = None, 0.0
    for info in queue:
        skel = info["plan_skeleton"]
        order = [g.values[0] for g in skel if g.operator.name == Pick.name]
        t_call = time.perf_counter() - T0
        if config.approach == "optimization":
            has_sat, metrics, exceeded = optimizer(info, timer, visualizer)
        else:
            has_sat, metrics, exceeded = info["num_satisfying"] > 0, {}, False
        if has_sat and t_first is None:
            t_first = t_call + float(metrics.get("opt_start_to_first_sol", np.nan))
        rep = constraint_report(info, checker)
        opt_rows.append(dict(order=order, heuristic=info["heuristic"], satisfying_init=info["num_satisfying"],
                             satisfying_final=metrics.get("num_satisfying_final"),
                             opt_steps=len(metrics.get("loss", [])), constraints=rep,
                             elapsed=timer.elapsed("start_optimization")))
        _log.info(f"skeleton {order}: satisfying {metrics.get('num_satisfying_final')} after "
                  f"{len(metrics.get('loss', []))} steps; " + ", ".join(f"{k}:{v}" for k, v in rep.items()
                                                                         if not k.endswith("/cols")))
        _log.info("  per timestep: " + ", ".join(f"{k}:{v}" for k, v in rep.items() if k.endswith("/cols")))
        if has_sat and motion_tries <= 0:            # arrangement only (motion planned elsewhere)
            part = satisfying_particles(info, checker, reducer, 1)[0]
            result = dict(skeleton=[str(g) for g in skel], order=order, steps=decode(skel, part, spec),
                          motion=dict(segments=[], placed=[], ok=False, failure="motion disabled", motion_s=0.0),
                          t_opt=time.perf_counter() - T0)
            break
        if has_sat:
            t_opt = time.perf_counter() - T0
            if motion_gen is None:
                t1 = time.perf_counter()
                motion_gen = tuple(make_motion_gen(env, world, D.install_fr3(scene["arm_limits"], scene["q_init"], robot_dir),
                                                   act) for act in (free_margin, config.world_activation_distance))
                if config.warmup_motion_gen:
                    for mg in motion_gen:
                        mg.warmup()
                t_mg_setup = time.perf_counter() - t1
            for k, part in enumerate(satisfying_particles(info, checker, reducer, motion_tries)):
                mres = solve_motion(motion_gen, skel, part, world, spec, init_pose)
                attempts.append(dict(order=order, particle=k, ok=mres["ok"], failure=mres["failure"],
                                     placed=mres["placed"], motion_s=mres["motion_s"]))
                _log.info(f"  motion particle {k}: ok={mres['ok']} placed={mres['placed']} {mres['failure']}")
                cand = dict(skeleton=[str(g) for g in skel], order=order, steps=decode(skel, part, spec),
                            motion=mres, t_opt=t_opt)
                if result is None or len(mres["placed"]) > len(result["motion"]["placed"]):
                    result = cand
                if mres["ok"]:
                    break
            if result is not None and result["motion"]["ok"]:
                break
        if exceeded:
            break
    T_total = time.perf_counter() - T0
    return dict(
        setting=scene["setting"], seed=scene["seed"], found=t_first is not None, t_first_s=t_first, t_init_s=t_init,
        t_total_s=T_total, t_setup_s=t_setup, t_motion_gen_setup_s=t_mg_setup,
        t_motion_s=sum(a["motion_s"] for a in attempts), num_particles=config.num_particles,
        num_opt_steps=config.num_opt_steps, max_loop_dur=config.max_loop_dur, num_initial_plans=n_init,
        free_margin=free_margin, motion_tries=motion_tries, ik_init=ik_init,
        fk_check=fk, skeletons=opt_rows, motion_attempts=attempts, plan=result,
        timer={k: v for k, v in timer.get_summaries().items()} if hasattr(timer, "get_summaries") else {},
    )
