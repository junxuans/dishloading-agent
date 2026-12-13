#!/usr/bin/env python3
"""Train the trajectory diffusion model on RRT paths from this scene, then run it.

Demonstrations are joint paths for the simple-cup pick-and-place (seeds other than
the eval seed) plus random collision-free pairs. The eval seed is held out.

    python scripts/train_diffusion_planner.py
    python scripts/train_diffusion_planner.py --epochs 200 --eval-seed 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dish_arrange.contracts import GRIPPER_OPEN, HOME_Q, Placement  # noqa: E402
from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.planning.diffusion_planner import (  # noqa: E402
    CHECKPOINT, HORIZON, build_unet, fit_horizon, load_bundle, make_scheduler, normalize_q,
)
from dish_arrange.planning.episode import rim_grasp  # noqa: E402
from dish_arrange.planning.pick_place import (  # noqa: E402
    APPROACH_Z, HOVER_Z, LIFT_Z, PLACE_Z, ik_to_tcp, plan_pick_place,
)
from dish_arrange.planning.rrt import DIST_TOL, joint_limits, plan_to_config  # noqa: E402
from dish_arrange.scene import SceneConfig  # noqa: E402

PATHS = CHECKPOINT.parent / "paths.npz"
MUG = "mug_0"


def configuration_free(env, q, gripper, held, grasp_in_object):
    env.set_arm_q(q)
    env.set_gripper(gripper)
    if held is not None:
        env.set_object_T(held, env.T_world_tcp() @ np.linalg.inv(grasp_in_object))
    return not any(c["dist"] <= DIST_TOL for c in env.forbidden_contacts(held))


def draw_configuration(env, rng, gripper, held, grasp_in_object):
    lo, hi = joint_limits(env.model)
    state = env.get_state()
    try:
        for _ in range(25):
            q = np.clip(HOME_Q + rng.normal(0, 0.45, size=7), lo, hi)
            if configuration_free(env, q, gripper, held, grasp_in_object):
                return q
        return None
    finally:
        env.set_state(state)


def slot_placement(env):
    handle = env.assets[MUG].meta.get("decomposer_info", {}).get("handle_dir_deg") or 90.0
    transform = env.rack_slot_poses(MUG, orientation="upright",
                                    yaw_in_rack=np.radians(-handle))["slot_1"]
    return Placement(object_id=MUG, T_world_obj=transform, slot="slot_1", energy=0.0)


def ik_targets(env, grasp, placement):
    grasp_pose = grasp.tcp_in_world(env.T_world_obj(MUG))
    approach = grasp_pose.copy()
    approach[2, 3] += APPROACH_Z
    lift = grasp_pose.copy()
    lift[2, 3] += LIFT_Z
    place = grasp.tcp_in_world(placement.T_world_obj)
    hover = place.copy()
    hover[2, 3] += HOVER_Z
    down = place.copy()
    down[2, 3] += PLACE_Z
    cursor = env.arm_q.copy()
    targets = {}
    for name, transform in (("approach", approach), ("grasp", grasp_pose), ("lift", lift),
                            ("transport", hover), ("release", down)):
        q, ok, _, _ = ik_to_tcp(env, transform, cursor)
        if not ok:
            return None
        targets[name] = q
        cursor = q
    targets["retreat"] = targets["transport"]
    return targets


def keep_plan(env, q_start, q_goal, gripper, held, grasp_in_object, seed):
    result = plan_to_config(
        env, q_goal, q_start, held_object=held, T_obj_tcp=grasp_in_object,
        gripper=gripper, seed=seed, max_iter=800,
    )
    if not result.ok:
        return None
    return fit_horizon(result.joint_traj, HORIZON)


def task_paths(env, seed):
    env.reset(seed=seed)
    grasp = rim_grasp(env, MUG)
    placement = slot_placement(env)
    targets = ik_targets(env, grasp, placement)
    if targets is None:
        return []
    found = []
    segments = [
        ("approach", env.arm_q, targets["approach"], GRIPPER_OPEN, None),
        ("grasp", targets["approach"], targets["grasp"], GRIPPER_OPEN, None),
        ("transport", targets["lift"], targets["transport"], 0.0, grasp.T_obj_tcp),
        ("release", targets["transport"], targets["release"], 0.0, grasp.T_obj_tcp),
    ]
    for _name, q_start, q_goal, gripper, grasp_in_object in segments:
        held = None if grasp_in_object is None else MUG
        path = keep_plan(env, q_start, q_goal, gripper, held, grasp_in_object, seed)
        if path is not None:
            found.append(path)
    env.set_object_T(MUG, placement.T_world_obj)
    path = keep_plan(env, targets["release"], targets["retreat"], GRIPPER_OPEN, None, None, seed)
    if path is not None:
        found.append(path)
    return found


def random_paths(env, rng, count):
    found = []
    attempts = 0
    while len(found) < count and attempts < count * 8:
        attempts += 1
        carry = attempts % 2 == 0
        env.reset(seed=int(rng.integers(1, 80)))
        grasp = rim_grasp(env, MUG)
        gripper = 0.0 if carry else GRIPPER_OPEN
        held = MUG if carry else None
        grasp_in_object = grasp.T_obj_tcp if carry else None
        q_start = draw_configuration(env, rng, gripper, held, grasp_in_object)
        q_goal = draw_configuration(env, rng, gripper, held, grasp_in_object)
        if q_start is None or q_goal is None:
            continue
        path = keep_plan(env, q_start, q_goal, gripper, held, grasp_in_object, int(rng.integers(1, 10_000)))
        if path is not None:
            found.append(path)
    return found


def collect(eval_seed, task_seeds, random_count):
    env = DishArrangeEnv(SceneConfig.simple(1), seed=1)
    rows = []
    for seed in task_seeds:
        if seed == eval_seed:
            continue
        got = task_paths(env, seed)
        rows.extend(got)
        print(f"  task seed {seed}: {len(got)} paths (total {len(rows)})")
    rng = np.random.default_rng(0)
    extra = random_paths(env, rng, random_count)
    rows.extend(extra)
    print(f"  random pairs: {len(extra)}")
    paths = np.stack(rows).astype(np.float32)
    reversed_paths = paths[:, ::-1, :].copy()
    paths = np.concatenate([paths, reversed_paths], axis=0)
    lo, hi = joint_limits(env.model)
    return paths, lo.astype(np.float32), hi.astype(np.float32)


def train(paths, lo, hi, epochs, batch_size):
    import torch

    model = build_unet()
    scheduler = make_scheduler("ddpm")
    normalized = torch.tensor(normalize_q(paths, lo, hi)).transpose(1, 2).contiguous()
    start_q = normalized[:, :, 0]
    goal_q = normalized[:, :, -1]
    condition = torch.cat([
        start_q[:, :, None].expand(-1, -1, normalized.shape[-1]),
        goal_q[:, :, None].expand(-1, -1, normalized.shape[-1]),
    ], dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    last = None
    for epoch in range(epochs):
        order = torch.randperm(normalized.shape[0])
        total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = normalized[index]
            noise = torch.randn_like(batch)
            times = torch.randint(0, scheduler.config.num_train_timesteps, (batch.shape[0],))
            noisy = scheduler.add_noise(batch, noise, times)
            clean = model(torch.cat([noisy, condition[index]], dim=1), times).sample
            loss = torch.nn.functional.mse_loss(clean, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * batch.shape[0]
            seen += batch.shape[0]
        last = total / max(seen, 1)
        if epoch == 0 or (epoch + 1) % 25 == 0 or epoch + 1 == epochs:
            print(f"  epoch {epoch + 1:3d}  x0 mse {last:.4f}", flush=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "lo": lo, "hi": hi, "horizon": HORIZON}, CHECKPOINT)
    load_bundle.cache = None
    print(f"  wrote {CHECKPOINT}")
    return last


def evaluate(seed):
    load_bundle()
    env = DishArrangeEnv(SceneConfig.simple(1), seed=seed)
    env.reset(seed=seed)
    grasp = rim_grasp(env, MUG)
    placement = slot_placement(env)
    t0 = time.perf_counter()
    result = plan_pick_place(env, grasp, placement, seed=seed, planner="diffusion")
    plan_s = time.perf_counter() - t0
    if not result.ok:
        print(f"diffusion plan failed in {plan_s:.1f}s phase={result.phase} {result.reason}")
        return False
    t1 = time.perf_counter()
    env.follow_trajectory(result.joint_traj, result.gripper_cmds, steps_per_waypoint=4)
    env.settle(300)
    exec_s = time.perf_counter() - t1
    report = env.check_stability([MUG])[MUG]
    supports = env.object_supports(MUG)
    ok = report["stable"] and "rack" in supports and "finger" not in supports
    pos = env.get_object_pose(MUG)[0]
    xy_mm = float(np.linalg.norm(pos[:2] - placement.T_world_obj[:2, 3]) * 1000)
    print(f"diffusion ok={ok} plan={plan_s:.1f}s exec={exec_s:.1f}s "
          f"samples={len(result.joint_traj)} xy={xy_mm:.0f} mm supports={supports}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--task-seeds", type=int, default=8)
    parser.add_argument("--random-paths", type=int, default=16)
    parser.add_argument("--recollect", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if args.eval_only:
        print(f"held-out pick-and-place, seed {args.eval_seed}")
        if not evaluate(args.eval_seed):
            raise SystemExit(1)
        return

    if PATHS.is_file() and not args.recollect:
        blob = np.load(PATHS)
        paths, lo, hi = blob["paths"], blob["lo"], blob["hi"]
        print(f"loaded {len(paths)} paths from {PATHS}")
    else:
        print("collecting RRT demonstrations")
        paths, lo, hi = collect(args.eval_seed, range(args.task_seeds + 1), args.random_paths)
        PATHS.parent.mkdir(parents=True, exist_ok=True)
        np.savez(PATHS, paths=paths, lo=lo, hi=hi)
        print(f"saved {len(paths)} paths")
    print(f"training on {len(paths)} trajectories, horizon {HORIZON}")
    train(paths, lo, hi, args.epochs, batch_size=16)
    print(f"held-out pick-and-place, seed {args.eval_seed}")
    if not evaluate(args.eval_seed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
