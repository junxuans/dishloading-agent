"""CPU stage: execute a cuTAMP plan via ``task_plan.TaskPlan`` in MuJoCo with the shared judge.

Two variants per scene:
* ``curobo``: cuTAMP's own cuRobo MotionGen trajectories replayed with the shared gripper
  closing/opening holds and stability/orientation judge.
* ``ourplanner``: cuTAMP's placements, grasps, and order handed to our 7-DoF RRT-Connect
  ``plan_task(env, specs, reorder=False)`` and executed in MuJoCo.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from ....contracts import Grasp, MotionResult, Placement
from ... import policy
from ...task_plan import Blame, Step, TaskPlan, execute_task, plan_task
from .export import ROOT, scene_env


def _install_planner():
    from ... import planner_tweaks
    from ...agentic.service import MAX_UP_FOR, PLACE_Z_FOR
    planner_tweaks.install(task_planner=True)
    return PLACE_Z_FOR, MAX_UP_FOR


def _grasp(scene, oid: str, idx: int) -> Grasp:
    g = scene["objects"][oid]["grasps"][idx]
    return Grasp(object_id=oid, T_obj_tcp=np.asarray(g["T_obj_tcp"]), width=g["width"], score=g["score"], name=g["name"])


def _cell_of(scene, T: np.ndarray) -> Optional[int]:
    x, y = T[0, 3], T[1, 3]
    for k, (x0, x1, y0, y1) in enumerate(scene["cells"]):
        if x0 - scene["front_allow"] <= x <= x1 and y0 <= y <= y1:
            return k
    return None


def check_scene(env, scene, tol: float = 1e-6) -> float:
    """Max |T_world_obj(rebuilt env) - T_world_obj(exported)| (the CPU job rebuilds the same staged scene)."""
    return max(float(np.abs(env.T_world_obj(o) - scene["objects"][o]["T_world_obj"]).max()) for o in scene["object_ids"])


def curobo_taskplan(env, scene, res: dict) -> TaskPlan:
    """cuTAMP + cuRobo plan -> TaskPlan (see module docstring)."""
    from ....planning import pick_place as pp
    from ... import planner_tweaks as pt
    initial = env.get_state()
    plan = res.get("plan")
    if not plan:
        return TaskPlan(steps=[], joint_traj=None, gripper_cmds=None, order=[], planning_s=res["t_total_s"],
                        blame=Blame("", "search", "cuTAMP found no satisfying particle", "pose"), complete=False,
                        initial_state=initial, seed=scene["seed"])
    by_obj = {s["object"]: s for s in plan["steps"]}
    grasps = {o: _grasp(scene, o, s["grasp_idx"]) for o, s in by_obj.items()}
    grip = 0.04                 # gripper command: pre-grasp opening of the object being approached, pinch while held
    pieces, per_obj = [], {}
    for seg in plan["motion"]["segments"]:
        if seg[0] == "traj":
            _, obj, phase, pos, dt = seg
            if phase in ("approach", "grasp"):
                grip = pp.pre_grasp_opening(grasps[obj])
            pieces.append((np.asarray(pos, dtype=np.float64), np.full(len(pos), grip)))
            if obj:
                per_obj.setdefault(obj, []).append(pieces[-1])
        else:
            _, obj, what = seg
            q = pieces[-1][0][-1]
            g = grasps[obj]
            pre, pinch = pp.pre_grasp_opening(g), pp.pinch_opening(env, g)
            if what == "close":
                hold = [pp.hold_gripper(q, pre, pre, pp.SETTLE_STEPS), pp.hold_gripper(q, pre, pinch, pp.CLOSE_STEPS)]
                grip = pinch
            else:
                n_open = pt.OPEN_STEPS_LEAN if pt.is_lean(env, obj) else pp.OPEN_STEPS
                hold = [pp.hold_gripper(q, pinch, pinch, pp.SETTLE_STEPS), pp.hold_gripper(q, pinch, pre, n_open),
                        pp.hold_gripper(q, pre, pre, pp.SETTLE_STEPS)]
                grip = pre
            pieces.extend(hold)
            per_obj.setdefault(obj, []).extend(hold)
    steps = []
    for o in plan["motion"]["placed"]:
        s = by_obj[o]
        T = np.asarray(s["T_world_obj"])
        tr = np.vstack([p[0] for p in per_obj[o]]); gr = np.concatenate([p[1] for p in per_obj[o]])
        k = _cell_of(scene, T)
        steps.append(Step(o, grasps[o], Placement(o, T, slot=None if k is None else f"cell{k}"),
                          MotionResult(status="success", joint_traj=tr, gripper_cmds=gr, phase="retreat"),
                          T.copy(), T.copy(), 0.0))
    traj = np.vstack([p[0] for p in pieces]) if pieces else None
    grips = np.concatenate([p[1] for p in pieces]) if pieces else None
    ok = bool(plan["motion"]["ok"]) and len(plan["motion"]["placed"]) == len(scene["object_ids"])
    blame = None if ok else Blame(plan["motion"]["failure"].split(" ")[0] if plan["motion"]["failure"] else "",
                                  "motion", plan["motion"]["failure"] or "incomplete", "pose")
    return TaskPlan(steps=steps, joint_traj=traj, gripper_cmds=grips,
                    order=list(plan["motion"]["placed"]) + [o for o in plan["order"] if o not in plan["motion"]["placed"]],
                    planning_s=res["t_total_s"], blame=blame, complete=ok, initial_state=initial, seed=scene["seed"])


def ourplanner_taskplan(env, scene, res: dict) -> TaskPlan:
    """cuTAMP arrangement (placements, grasps, order) -> ``plan_task(reorder=False)``."""
    place_z_for, max_up_for = _install_planner()
    plan = res.get("plan")
    if not plan:
        return TaskPlan(steps=[], joint_traj=None, gripper_cmds=None, order=[], planning_s=0.0,
                        blame=Blame("", "search", "cuTAMP found no satisfying particle", "pose"), complete=False,
                        initial_state=env.get_state(), seed=scene["seed"])
    specs = []
    for s in plan["steps"]:
        o, gi = s["object"], s["grasp_idx"]
        G = len(scene["objects"][o]["grasps"])
        gl = [_grasp(scene, o, gi)] + [_grasp(scene, o, j) for j in range(G) if j != gi]
        k = _cell_of(scene, np.asarray(s["T_world_obj"]))
        specs.append((Placement(o, np.asarray(s["T_world_obj"]), slot=None if k is None else f"cell{k}"), gl))
    return plan_task(env, specs, seed=scene["seed"], place_z_for=place_z_for, max_up_for=max_up_for,
                     reorder=False)


def run_variant(scene: dict, res: dict, variant: str, record: Optional[str] = None) -> dict:
    env = scene_env(scene["setting"], scene["seed"])
    _install_planner()
    drift = check_scene(env, scene)
    t0 = time.perf_counter()
    tp = curobo_taskplan(env, scene, res) if variant == "curobo" else ourplanner_taskplan(env, scene, res)
    t_conv = time.perf_counter() - t0
    out = execute_task(env, tp, record_path=record) if tp.steps else dict(success=False, objects=[])
    objs = {o["object"]: o for o in out.get("objects", [])}
    plan = res.get("plan") or {}
    steps = {s["object"]: s for s in plan.get("steps", [])}
    t_cutamp = plan.get("t_opt", res["t_total_s"])
    t_plan = res["t_total_s"] if variant == "curobo" else t_cutamp + tp.planning_s
    row = dict(
        seed=scene["seed"], factors="cutamp", method=f"cutamp_{variant}", variant=variant,
        success=bool(out.get("success")), complete=bool(tp.complete),
        placed=sum(1 for v in objs.values() if v.get("placed")), n=len(scene["object_ids"]),
        cells=[_cell_of(scene, np.asarray(steps[o]["T_world_obj"])) if o in steps else None for o in scene["object_ids"]],
        edits=[], t_grasp=scene["t_grasp"], t_plan=t_plan, t_plan_s=t_plan,
        objects=objs, blame=None if tp.blame is None else vars(tp.blame), joint=False, order=list(tp.order),
        planned_tilt={o: s["tilt_deg"] for o, s in steps.items()},
        planned_grasp={o: s["grasp"] for o, s in steps.items()},
        cutamp=dict(found=res["found"], t_first_s=res["t_first_s"], t_opt_s=t_cutamp, t_total_s=res["t_total_s"],
                    t_init_s=res["t_init_s"], t_motion_s=res["t_motion_s"], t_motion_gen_setup_s=res["t_motion_gen_setup_s"],
                    t_setup_s=res["t_setup_s"], num_particles=res["num_particles"], num_opt_steps=res["num_opt_steps"],
                    max_loop_dur=res["max_loop_dur"], num_initial_plans=res["num_initial_plans"],
                    fk_check=res["fk_check"], motion_attempts=res["motion_attempts"],
                    skeletons=[{k: v for k, v in r.items()} for r in res["skeletons"]],
                    motion_ok=bool(plan.get("motion", {}).get("ok", False)),
                    motion_failure=plan.get("motion", {}).get("failure", ""), gpu=res.get("gpu")),
        exec=dict(t_convert_s=t_conv, exec_s=out.get("exec_s"), n_waypoints=tp.n_waypoints, scene_check=drift,
                  our_plan_s=None if variant == "curobo" else tp.planning_s),
    )
    print(f"[{scene['setting']} seed {scene['seed']} {variant}] success={row['success']} placed={row['placed']}/{row['n']} "
          f"complete={row['complete']} t_plan={t_plan:.1f}s blame={row['blame'] and row['blame']['reason'][:80]}")
    for o, v in objs.items():
        print(f"    {o:8s} placed={v['placed']} stable={v['stable']} orient={v['orientation_ok']} "
              f"tilt={v['facing']['tilt_deg']:.0f} (planned {steps.get(o, {}).get('tilt_deg', float('nan')):.0f}) "
              f"supports={v['supports']}")
    return row
