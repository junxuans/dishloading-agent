#!/usr/bin/env python3
"""LNDF rim grasps on new utensils, placed at fixed rack goals with fallbacks.

    python scripts/lndf_utensils.py demos                 # record + lift-validate demos on TRAIN designs
    python scripts/lndf_utensils.py demos --category bowl --format physical
    python scripts/lndf_utensils.py predict               # LNDF on every TEST design: where do grasps land?
    python scripts/lndf_utensils.py lift                  # execute the best LNDF grasp on every TEST design
    python scripts/lndf_utensils.py episodes --seeds 5    # 3 TEST utensils per scene -> fixed rack slots
    python scripts/lndf_utensils.py episodes --live       # watch it (mjpython on macOS)

Needs the LNDF environment (``LNDF/.venv``, weights, patched ``LNDF/lndf_robot``; see
LNDF/README.md). Outputs go to ``outputs/lndf_utensils/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dish_arrange.contracts import GRIPPER_OPEN, Grasp, Placement, euler_xyz_to_quat  # noqa: E402
from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.grasp.lndf import DATA, DEMO_DIR, lndf_grasps, predict, record_demo  # noqa: E402
from dish_arrange.planning.fallback import Budget, Goal, held, run_fixed_goals, follow  # noqa: E402
from dish_arrange.planning.pick_place import plan_pick_place  # noqa: E402
from dish_arrange.rack import RackConfig  # noqa: E402
from dish_arrange.scene import SceneConfig  # noqa: E402
from dish_arrange.utensils import CATALOG, TEST, TRAIN, pre_grasp_width, rim_pinch, utensil_spec  # noqa: E402

SPAWN_REGION = (0.30, 0.68, -0.07, 0.45)
RACK = RackConfig(n_slots=3, slot_spacing=0.19, pos=(0.50, -0.40, 0.0))


def single_env(design, seed, pos=None, yaw=None):
    rng = np.random.default_rng(seed)
    env = DishArrangeEnv(SceneConfig(objects=[utensil_spec("dish", design)], name=design,
                                     rack=RACK), seed=seed)
    if pos is None:
        pos = np.array([rng.uniform(0.40, 0.58), rng.uniform(0.05, 0.35), 0.0])
    if yaw is None:
        yaw = rng.uniform(-np.pi, np.pi)
    env.reset(seed=seed, randomize=False, settle_steps=60,
              object_poses={"dish": (np.asarray(pos), euler_xyz_to_quat(0, 0, yaw))})
    return env


def lift_test(env, oid, grasp, seed=0):
    """Plan the full pick-and-place back onto the same spot, execute up to the lift, check held."""
    T_here = env.T_world_obj(oid).copy()
    res = plan_pick_place(env, grasp, Placement(oid, T_here), seed=seed)
    if not res.ok:
        return False, f"plan {res.phase}: {res.reason}"
    k = int(res.extra["held_check"])
    follow(env, res.joint_traj[:k], res.gripper_cmds[:k], oid, {}, open_w=grasp.width)
    ok = held(env, oid, float(T_here[2, 3]))
    return ok, f"z={env.get_object_pose(oid)[0][2]:.3f}"


# --------------------------------------------------------------------------- demos
def cmd_demos(args):
    """Rim-pinch demonstrations on TRAIN designs; keep only those that lift the object."""
    normalize_cloud = args.format == "normalized"
    demo_dir = args.output or (DEMO_DIR if normalize_cloud else DATA / "physical_demos")
    designs = [name for name in TRAIN if args.category is None or CATALOG[name].category == args.category]
    kept, total = 0, 0
    for name in designs:
        d = CATALOG[name]
        for k in range(args.per_design):
            seed = 100 + 10 * k
            env = single_env(name, seed)
            asset = env.assets["dish"]
            # Mugs: always opposite the handle. Symmetric objects: any azimuth.
            az = -90.0 if d.handle else float(np.random.default_rng(seed).uniform(-180, 180))
            # Pads parallel to the wall when the hand clears the table, else the largest tilt
            # that does, then shallower pinches (low plates). Restored between tries.
            state = env.get_state()
            tries = [(depth, align) for depth in (None, 0.009, 0.007) for align in (1.0, 0.75, 0.5, 0.25, 0.0)]
            for depth, align in tries:
                T = rim_pinch(asset, depth=depth, azimuth_deg=az, align=align)
                grasp = Grasp("dish", T, pre_grasp_width(asset), approach_dir_obj=T[:3, 2].copy(), name="rim_demo")
                ok, detail = lift_test(env, "dish", grasp, seed=k)
                tilt = float(np.degrees(np.arccos(np.clip(env.T_world_obj("dish")[2, 2], -1, 1))))
                env.set_state(state)
                if ok:
                    break
            path = demo_dir / d.category / f"grasp_demo_{name}_{k}.npz"
            total += 1
            if ok:
                record_demo(env, "dish", T, path, shape_id=name, normalize_cloud=normalize_cloud)
                kept += 1
            detail += f" align={align:.2f} in-hand tilt={tilt:.0f}deg"
            print(f"demo {name:18} #{k} az={az:+6.0f} {'kept' if ok else 'DROPPED'} {detail}", flush=True)
    print(f"kept {kept}/{total} demonstrations in {demo_dir}")


# --------------------------------------------------------------------------- predict
def cmd_predict(args):
    """Run LNDF on each TEST design at a random pose; report where the candidates land."""
    rows = []
    for name in args.designs or TEST:
        for k in range(args.poses):
            env = single_env(name, 500 + k)
            t0 = time.perf_counter()
            cands = predict(env, "dish", starts=args.starts, iterations=args.iterations, seed=0)
            secs = time.perf_counter() - t0
            grasps = lndf_grasps(env, "dish", n=6, seed=0, starts=args.starts, iterations=args.iterations)
            best = min(cands, key=lambda c: c.loss)
            labels = [c.label for c in sorted(cands, key=lambda c: c.loss)]
            kept_labels = [g.name.split("_", 3)[-1] for g in grasps]
            row = dict(design=name, pose=k, best_label=best.label, best_loss=round(best.loss, 4),
                       all_labels=labels, kept=kept_labels, seconds=round(secs, 1))
            rows.append(row)
            print(f"{name:20} pose {k}: best={best.label:6} kept={kept_labels} all={labels} ({secs:.0f}s)",
                  flush=True)
    rim_best = sum(r["best_label"] == "rim" for r in rows)
    rim_kept = sum(bool(r["kept"]) and r["kept"][0] == "rim" for r in rows)
    print(f"lowest-loss start on the rim: {rim_best}/{len(rows)}; first kept candidate on the rim: "
          f"{rim_kept}/{len(rows)}")
    out = DATA / "predict.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out}")


# --------------------------------------------------------------------------- lift
def cmd_lift(args):
    """Execute LNDF candidates on each TEST design until one lifts it."""
    rows = []
    for name in args.designs or TEST:
        for k in range(args.poses):
            env = single_env(name, 500 + k)
            grasps = lndf_grasps(env, "dish", n=6, seed=0, starts=args.starts, iterations=args.iterations)
            result = dict(design=name, pose=k, tries=[], held=False)
            for i, g in enumerate(grasps):
                state = env.get_state()       # a lift test only; episodes never reset
                ok, detail = lift_test(env, "dish", g, seed=i)
                result["tries"].append(dict(grasp=g.name, ok=ok, detail=detail))
                env.set_state(state)
                if ok:
                    result["held"] = True
                    result["first_try_held"] = i == 0
                    break
            rows.append(result)
            print(f"{name:20} pose {k}: {'held' if result['held'] else 'NOT held'} after "
                  f"{len(result['tries'])} grasp(s): {[t['grasp'] for t in result['tries']]}", flush=True)
    n_held = sum(r["held"] for r in rows)
    first = sum(r.get("first_try_held", False) for r in rows)
    print(f"held {n_held}/{len(rows)} (first candidate {first}/{len(rows)})")
    (DATA / "lift.json").write_text(json.dumps(rows, indent=1))


# --------------------------------------------------------------------------- episodes
def episode_designs(seed):
    """Three TEST utensils: a cup or mug, a bowl, and a plate (rotating through the designs)."""
    drink = [n for n in TEST if CATALOG[n].category in ("cup", "mug")]
    bowls = [n for n in TEST if CATALOG[n].category == "bowl"]
    plates = [n for n in TEST if CATALOG[n].category == "plate"]
    return [drink[seed % len(drink)], bowls[seed % len(bowls)], plates[seed % len(plates)]]


def fixed_goals(env, object_ids):
    """Object k -> rack slot k, upright. Handled mugs: handle along world +x (away from the robot).

    Symmetric objects only fix position and uprightness (``yaw_free``)."""
    goals = []
    for k, oid in enumerate(object_ids):
        meta = env.assets[oid].meta
        yaw = -np.pi / 2 if meta.get("handle") else 0.0
        T = env.rack_slot_poses(oid, orientation="upright", yaw_in_rack=yaw)[f"slot_{k}"]
        goals.append(Goal(oid, T, yaw_free=not meta.get("handle"), slot=f"slot_{k}"))
    return goals


def cmd_episodes(args):
    rows = []
    for seed in range(args.start, args.start + args.seeds):
        designs = episode_designs(seed)
        specs = [utensil_spec(f"obj_{i}", d) for i, d in enumerate(designs)]
        cfg = SceneConfig(objects=specs, rack=RACK, spawn_region=SPAWN_REGION, name=f"utensils_{seed}")
        env = DishArrangeEnv(cfg, seed=seed)
        env.reset(seed=seed)
        goals = fixed_goals(env, env.object_ids)
        print(f"\nseed {seed}: {designs}", flush=True)

        def source(env_, oid, rnd, exclude):
            if args.grasps == "scripted":
                T = rim_pinch(env_.assets[oid])
                return [Grasp(oid, T, pre_grasp_width(env_.assets[oid]), approach_dir_obj=T[:3, 2].copy(),
                              name="scripted_rim")]
            return lndf_grasps(env_, oid, n=args.n_grasps, seed=rnd, starts=args.starts,
                               iterations=args.iterations, exclude=exclude)

        viewer = None
        if args.live:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
            real = env.step

            def step(*a, **kw):
                obs = real(*a, **kw)
                if viewer.is_running():
                    viewer.sync()
                return obs
            env.step = step
        out = run_fixed_goals(env, goals, source, Budget(executions=args.max_exec))
        if viewer is not None:
            viewer.close()
        labels = {}
        for oid, res in out["objects"].items():
            if res.get("grasp"):
                labels[oid] = res["grasp"].split("_", 3)[-1]
        failed_exec = sum(1 for r in out["log"] if r["event"] in ("lift", "place") and not r["ok"])
        row = dict(seed=seed, designs=designs, success=out["success"], final=out["final"],
                   objects=out["objects"], grasp_labels=labels, plans=out["plans"],
                   executions=out["executions"], failed_executions=failed_exec, seconds=out["seconds"])
        rows.append(row)
        placed = sum(v["seated"] and v["goal_err_mm"] < 30 for v in out["final"].values())
        print(f"seed {seed}: {'SUCCESS' if out['success'] else 'partial'} {placed}/3 placed, "
              f"{out['executions']} executions ({failed_exec} failed, recovered or not), "
              f"{out['plans']} plans, {out['seconds']:.0f}s, grasps={labels}", flush=True)
        (DATA / "episodes").mkdir(parents=True, exist_ok=True)
        (DATA / "episodes" / f"seed_{seed}.json").write_text(json.dumps(
            {**row, "log": out["log"]}, indent=1, default=str))
    n_ok = sum(r["success"] for r in rows)
    n_obj = sum(sum(v["seated"] and v["goal_err_mm"] < 30 for v in r["final"].values()) for r in rows)
    print(f"\nepisodes fully successful: {n_ok}/{len(rows)}; objects placed: {n_obj}/{3 * len(rows)}")
    (DATA / f"episodes_{args.grasps}.json").write_text(json.dumps(rows, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demos")
    d.add_argument("--per-design", type=int, default=3)
    d.add_argument("--category", choices=("cup", "mug", "bowl", "plate"),
                   help="Collect a single category of training designs")
    d.add_argument("--format", choices=("normalized", "physical"), default="normalized",
                   help="Use physical coordinates for the manual LNDF worker")
    d.add_argument("--output", type=Path, help="Dataset root, with one subdirectory per category")
    for name in ("predict", "lift", "episodes"):
        s = sub.add_parser(name)
        s.add_argument("--starts", type=int, default=12)
        s.add_argument("--iterations", type=int, default=300)
        if name != "episodes":
            s.add_argument("--designs", nargs="*")
            s.add_argument("--poses", type=int, default=2)
    e = sub.choices["episodes"]
    e.add_argument("--seeds", type=int, default=5)
    e.add_argument("--start", type=int, default=0)
    e.add_argument("--n-grasps", type=int, default=6)
    e.add_argument("--max-exec", type=int, default=12)
    e.add_argument("--grasps", choices=("lndf", "scripted"), default="lndf")
    e.add_argument("--live", action="store_true")
    args = p.parse_args()
    if args.cmd == "demos" and args.per_design < 1:
        d.error("--per-design must be positive")
    DATA.mkdir(parents=True, exist_ok=True)
    {"demos": cmd_demos, "predict": cmd_predict, "lift": cmd_lift, "episodes": cmd_episodes}[args.cmd](args)


if __name__ == "__main__":
    main()
