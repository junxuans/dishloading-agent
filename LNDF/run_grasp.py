"""Edit SETTINGS below, then run this file to predict and inspect a mug grasp.

Reads original manual demos, scales object AND query geometry consistently, and
matches individual LNDF demonstration descriptors. Simulation
runs in the project environment; PyTorch runs automatically in LNDF/.venv.
Inference uses the known simulator object pose to put every cloud in its object frame.
No activation is required. CLI arguments optionally override the settings.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

# ---------------- SETTINGS: edit here, then run this file ----------------
MUG_ID = "1bc5d303ff4d6e7e1113901b72a68e7c"  # NDF ID or unique prefix
MESH_SCALE = 0.3
SCENE_SEED = 24                            # Change to move the mug on the table
NORMALIZE = True                          # One coordinate scale for objects, TCPs AND queries
DEMO_DIR = REPO / "LNDF/demonstrations"  # Read fresh originals each run
DEMO_INITIALIZATION = False                # Half of starts use object-relative demo poses; rest random
ITERATIONS = 100
STARTS = 10                           # At least 2; more explores more poses
QUERY_POINTS = 1000
PREDICTION_SEED = 69                     # Change to try different starts
OPEN_SIMULATION = True
OUTPUT_DIR = None                         # Auto: outputs/manual_grasp_consistent (originals preserved)
# -----------------------------------------------------------------------
SIM_PYTHON = REPO / ".venv/bin/python"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--mug-id", help="Overrides MUG_ID")
    target.add_argument("--target", type=Path, help="Restore a physical scene from an original demo NPZ")
    target.add_argument("--self-check", type=Path,
                        help="Use one original demo as reference and target; measure reconstruction error")
    parser.add_argument("--scale", type=float, default=MESH_SCALE)
    parser.add_argument("--scene-seed", type=int, default=SCENE_SEED)
    parser.add_argument("--sim-python", type=Path, default=SIM_PYTHON)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=NORMALIZE,
                        help="Consistently scale objects and queries to fit the network grid")
    parser.add_argument("--demo-initialization", action=argparse.BooleanOptionalAction,
                        default=DEMO_INITIALIZATION, help="Seed half the starts from known object-relative demos")
    parser.add_argument("--demos", type=Path,
                        help="Original physical-demo folder (converted copies are not used)")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/lndf_weights.pth")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--queries", type=int, default=QUERY_POINTS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=PREDICTION_SEED)
    parser.add_argument("--no-view", dest="view", action="store_false", default=OPEN_SIMULATION)
    parser.add_argument("--view-only", action="store_true", help="Open the saved result without predicting again")
    parser.add_argument("--reselect", action="store_true",
                        help="Check IK for saved candidates and select again without rerunning LNDF")
    args = parser.parse_args()
    if args.demos is None:
        args.demos = DEMO_DIR
    if args.output is None:
        name = "manual_grasp_self_check" if args.self_check else "manual_grasp_consistent"
        args.output = ROOT / "outputs" / name
    if args.starts < 2 or min(args.iterations, args.queries, args.threads) < 1:
        parser.error("Need starts >= 2 and positive iterations, queries, and threads")
    if not args.target and not args.mug_id and not args.self_check:
        args.mug_id = MUG_ID
    for key in ("sim_python", "demos", "weights", "output", "target", "self_check"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().absolute())
    return parser, args


def ensure_sim_python(python):
    """Switch before importing dependencies, even when launched from the LNDF env."""
    if not python.is_file():
        raise RuntimeError(f"Simulator Python not found: {python}")
    if Path(sys.prefix).resolve() != python.parent.parent.resolve():
        print(f"Using simulator Python: {python}", flush=True)
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(REPO))


def load_target(path):
    import numpy as np
    from scipy.spatial.transform import Rotation

    with np.load(path, allow_pickle=False) as data:
        if "demo_convention" in data:
            raise ValueError("--target must be an original physical-scene demo, not a converted demo")
        target = {key: data[key].copy() for key in
                  ("obj_pcd_ori", "obj_pose_world", "shapenet_id", "mesh_scale")}
    pose = target["obj_pose_world"]
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Target obj_pose_world must be finite xyz+xyzw")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    points = target["obj_pcd_ori"]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Target cloud must be a nonempty finite (N, 3) array")
    return target, T


def select_reachable(target, transforms, losses):
    """Rank LNDF candidates by loss, checking the same IK problem as the viewer.

    This only checks the TCP pose, not collisions, approach paths, or grasp stability.
    If none passes, keep the descriptor-best pose for inspection and report failure.
    """
    import numpy as np
    from dish_arrange import DishArrangeEnv, SceneConfig
    from dish_arrange.ik import solve_ik

    if (transforms.shape != (len(losses), 4, 4) or not len(losses)
            or not np.isfinite(transforms).all() or np.isnan(losses).any()
            or np.isneginf(losses).any() or not np.isfinite(losses).any()):
        raise ValueError("Expected finite candidate transforms (N, 4, 4) and losses (N,)")
    pose = target["obj_pose_world"]
    env = DishArrangeEnv(SceneConfig.ndf([target["shapenet_id"].item()], scale=float(target["mesh_scale"])))
    env.reset(object_poses={"mug_0": (pose[:3], np.r_[pose[6], pose[3:6]])}, settle_steps=0)
    reachable = np.zeros(len(losses), dtype=bool)
    pos_errors, rot_errors, joints = [], [], []
    print("Checking arm reachability for all saved starts...", flush=True)
    for i, T in enumerate(transforms):
        if not np.isfinite(losses[i]):
            pos_errors.append(np.inf)
            rot_errors.append(np.inf)
            joints.append(np.full(7, np.nan))
            print(f"  start {i}: outside network grid; excluded", flush=True)
            continue
        q, ok, pe, re = solve_ik(env.model, env.data, T[:3, 3], target_mat=T[:3, :3],
                                 q0=env.arm_q, max_iters=300, n_restarts=20)
        reachable[i] = ok
        pos_errors.append(pe)
        rot_errors.append(re)
        joints.append(q)
        print(f"  start {i}: loss={losses[i]:.6f} IK={'OK' if ok else 'FAILED'} "
              f"position={pe * 1000:.2f} mm rotation={np.degrees(re):.2f} deg", flush=True)
    valid = np.flatnonzero(reachable)
    best = int(valid[np.argmin(losses[valid])]) if len(valid) else int(np.argmin(losses))
    if len(valid):
        print(f"Selected start {best}: lowest loss among {len(valid)}/{len(losses)} IK-reachable candidates.", flush=True)
    else:
        print("No candidate passed IK. Keeping the lowest-loss pose for inspection only; "
              "try another prediction seed or scene pose.", flush=True)
    return best, dict(ik_success=reachable, ik_position_errors=np.asarray(pos_errors),
                      ik_rotation_errors=np.asarray(rot_errors), ik_joint_configs=np.asarray(joints),
                      descriptor_best_index=int(np.argmin(losses)))


def reselect(args):
    """Update only selection/replay files using the existing prediction candidates."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    path = args.output / "prediction.npz"
    result_path = args.output / "predicted_grasp.npz"
    with np.load(path, allow_pickle=False) as data:
        info = dict(data)
    if "losses" not in info:
        raise ValueError("Saved prediction has no candidate losses; rerun prediction once with the new runner")
    target, T_obj = load_target(result_path)
    with np.load(result_path, allow_pickle=False) as data:
        query = data["gripper_pts_uniform"].copy()
    best, diagnostics = select_reachable(target, info["candidates"], info["losses"])
    T_tcp = info["candidates"][best]
    info.update(diagnostics, best_index=best, T_world_tcp=T_tcp, T_obj_tcp=np.linalg.inv(T_obj) @ T_tcp)
    np.savez_compressed(path, **info)
    np.savez_compressed(result_path, **target,
                        ee_pose_world=np.r_[T_tcp[:3, 3], Rotation.from_matrix(T_tcp[:3, :3]).as_quat()],
                        gripper_pts_uniform=query)
    print(f"Updated {result_path} without rerunning LNDF.", flush=True)
    return result_path


def predict(args):
    import json
    import numpy as np
    from scipy.spatial.transform import Rotation
    from tempfile import TemporaryDirectory

    if not np.isfinite(args.scale) or args.scale <= 0:
        raise ValueError("Mesh scale must be positive and finite")
    demos = [args.self_check] if args.self_check else sorted(args.demos.glob("grasp_demo_*.npz"))
    if not demos:
        raise ValueError(f"No original demonstrations in {args.demos}")
    for path in demos:
        with np.load(path, allow_pickle=False) as data:
            if "demo_convention" in data:
                raise ValueError(f"{path}: choose original collector files, not converted demos")
    lndf_python = ROOT / ".venv/bin/python"
    for required in (lndf_python, args.weights):
        if not required.is_file():
            raise FileNotFoundError(f"Required LNDF file missing: {required}")
    args.output.mkdir(parents=True, exist_ok=True)
    target_path = args.self_check or args.target or args.output / "target_scene.npz"
    result_path = args.output / "predicted_grasp.npz"
    if target_path.resolve() in (result_path.resolve(), (args.output / "prediction.npz").resolve()):
        raise ValueError("Use a different --output to avoid overwriting the input target")
    if not args.target and not args.self_check:
        subprocess.run([str(args.sim_python), str(ROOT / "prepare_target.py"),
                        "--mug-id", args.mug_id, "--scale", str(args.scale),
                        "--seed", str(args.scene_seed), "--output", str(target_path)], check=True)
    target, T_obj = load_target(target_path)
    print(f"Target mug: {target['shapenet_id'].item()}", flush=True)
    print(f"Demos: {len(demos)} original files; each remains a separate descriptor target", flush=True)
    print(f"Normalization: {'consistent object + TCP + query scaling' if args.normalize else 'OFF'}", flush=True)
    print(f"CPU prediction: {args.iterations} iterations, {args.starts} starts, seed {args.seed}", flush=True)
    print(f"Output: {args.output}", flush=True)
    with TemporaryDirectory(prefix="prediction_", dir=args.output) as directory:
        temp = Path(directory)
        raw_path = temp / "prediction.npz"
        job = dict(manual=True, normalize=args.normalize, self_check=bool(args.self_check),
                   demo_initialization=args.demo_initialization and not args.self_check,
                   demos=[str(p) for p in demos], target=str(target_path), output=str(raw_path),
                   starts=args.starts, iterations=args.iterations, queries=args.queries, seed=args.seed)
        spec = temp / "job.json"
        spec.write_text(json.dumps(dict(weights=str(args.weights), threads=args.threads, jobs=[job])))
        worker_env = dict(os.environ, MPLCONFIGDIR=str(temp / "matplotlib"))
        subprocess.run([str(lndf_python), str(ROOT / "predict_batch.py"), str(spec)], check=True,
                       env=worker_env)
        with np.load(raw_path, allow_pickle=False) as data:
            raw = dict(data)
    transforms, losses = raw['candidates'], raw['losses']
    best, diagnostics = select_reachable(target, transforms, losses)
    T_tcp = transforms[best]
    report = json.loads(raw['report_json'].item())
    report['selected_start_after_ik'] = best
    report['selected_ik_success'] = bool(diagnostics['ik_success'][best])
    (args.output / "diagnostics.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.output / "prediction.npz", T_world_tcp=T_tcp,
                        T_obj_tcp=np.linalg.inv(T_obj) @ T_tcp, candidates=transforms,
                        losses=losses, best_index=best, **diagnostics,
                        grid_valid=raw['grid_valid'], normalization_factor=raw['normalization_factor'],
                        reference_demos=np.asarray([str(p) for p in demos]),
                        seed=args.seed, iterations=args.iterations, starts=args.starts,
                        normalized=args.normalize, queries=len(raw['query_points']))
    np.savez_compressed(result_path, **target,
                        ee_pose_world=np.r_[T_tcp[:3, 3], Rotation.from_matrix(T_tcp[:3, :3]).as_quat()],
                        gripper_pts_uniform=raw['query_points'])
    print("Selection checks IK only. Check collisions and physical grasp success in the viewer.", flush=True)
    print(f"Saved {result_path}", flush=True)
    return result_path


def show_result(python, path):
    if not path.is_file():
        raise FileNotFoundError(f"No prediction at {path}; run once without --view-only")
    print(f"Opening {path}\nViewer: C close, O open, E lift, Space pause/resume, Esc quit.", flush=True)
    # This viewer owns a GLFW window on the main thread; it does not use launch_passive.
    subprocess.run([str(python), str(REPO / "LNDF/visualize.py"), str(path)], check=True)


def main():
    parser, args = arguments()
    try:
        ensure_sim_python(args.sim_python)
        if args.reselect:
            result = reselect(args)
        elif args.view_only:
            result = args.output / "predicted_grasp.npz"
        else:
            result = predict(args)
        if args.view or args.view_only:
            show_result(args.sim_python, result)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Grasp runner: {error}\n")


if __name__ == "__main__":
    main()
